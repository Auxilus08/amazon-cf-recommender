"""
spark_pipeline.py — PySpark Offline Pipeline
Amazon CF Recommender — Big Data Edition

This is the OFFLINE pipeline that performs the heavy computation:
1. Loads the MovieLens dataset into Spark DataFrames
2. Builds a user-item interaction matrix
3. Computes item-item cosine similarity (distributed across all CPU cores)
4. Evaluates recommendation quality (Precision@K, Recall@K)
5. Saves the pre-computed similarity model to Parquet + Pickle

Run this ONCE (or whenever you want to rebuild the model).
The Streamlit app then loads the pre-computed model for fast serving.

Usage:
    python spark_pipeline.py --sample       # Quick start with ~100K ratings (~2 min)
    python spark_pipeline.py --full         # Full 25M dataset (~15 min)
    python spark_pipeline.py --download     # Download the full dataset only

Big Data Concepts Demonstrated:
    - Lazy Evaluation: Spark builds a DAG of transformations, executes on actions
    - Partitioning: Data is distributed across partitions for parallel processing
    - Shuffle Operations: Self-join triggers data redistribution across executors
    - Catalyst Optimizer: Spark SQL automatically optimizes the execution plan
    - Persistence: Cache intermediate DataFrames to avoid recomputation
    - Parquet: Columnar storage format for efficient analytics

Monitor the pipeline in real-time at http://localhost:4040 (Spark UI)
"""

import os
import sys
import time
import pickle
import argparse
from typing import Dict, List, Tuple

import pandas as pd
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from utils.spark_session import create_spark_session, get_spark_info
from utils.data_loader import (
    download_dataset,
    load_ratings_spark,
    load_movies_spark,
    get_dataset_stats,
    MOVIELENS_25M_URL,
)
from utils.evaluator import RecommenderEvaluator


# ── Configuration ───────────────────────────────────────────────────────────
MIN_RATINGS_PER_ITEM = 20       # Items with fewer ratings are filtered out (reduces noise)
MIN_RATINGS_PER_USER = 5        # Users with fewer ratings are filtered out
MAX_SIMILAR_ITEMS = 50          # Keep top-N most similar items per item
MIN_CO_RATERS = 3               # Minimum number of users who rated both items
SAMPLE_RATINGS_LIMIT = 100_000  # Number of ratings for sample mode


def filter_sparse_data(
    df: DataFrame,
    min_item_ratings: int = MIN_RATINGS_PER_ITEM,
    min_user_ratings: int = MIN_RATINGS_PER_USER,
) -> DataFrame:
    """
    Filter out items and users with too few ratings.

    Big Data Insight: Sparsity is the #1 challenge in collaborative filtering.
    A user-item matrix with 25M ratings across 160K users × 60K items is
    ~99.7% empty. Filtering reduces noise and computation cost.

    Args:
        df: Spark DataFrame with [userId, movieId, rating]
        min_item_ratings: Minimum ratings an item must have
        min_user_ratings: Minimum ratings a user must have

    Returns:
        Filtered DataFrame
    """
    print(f"  📏 Original dataset: {df.count():,} ratings")

    # Filter items with enough ratings
    item_counts = df.groupBy("movieId").count()
    popular_items = item_counts.filter(F.col("count") >= min_item_ratings)
    df = df.join(popular_items.select("movieId"), on="movieId", how="inner")

    # Filter users with enough ratings
    user_counts = df.groupBy("userId").count()
    active_users = user_counts.filter(F.col("count") >= min_user_ratings)
    df = df.join(active_users.select("userId"), on="userId", how="inner")

    print(f"  📏 After filtering: {df.count():,} ratings")

    return df


def compute_cosine_similarity(
    ratings_df: DataFrame,
    max_neighbors: int = MAX_SIMILAR_ITEMS,
    min_co_raters: int = MIN_CO_RATERS,
) -> DataFrame:
    """
    Compute item-item cosine similarity using PySpark distributed computation.

    This is the core Big Data computation. Here's what happens:

    1. SELF-JOIN: For each user, join their ratings with themselves to create
       all (item_i, item_j) pairs that share at least one user.
       This is the most expensive operation — O(n²) item pairs per user.

    2. AGGREGATION: For each item pair, compute:
       - dot_product = Σ(rating_i × rating_j)  — numerator of cosine
       - norm_i = √Σ(rating_i²)                — denominator part 1
       - norm_j = √Σ(rating_j²)                — denominator part 2
       - n_common = count of shared users       — for filtering

    3. COSINE SIMILARITY:
       sim(i, j) = dot_product / (norm_i × norm_j)

    4. TOP-K: Keep only the top-K most similar items per item using a
       window function (distributed top-K selection).

    Big Data Notes:
    - The self-join causes a SHUFFLE: data is redistributed across partitions
    - We filter early (item_i < item_j) to avoid duplicate pairs and self-pairs
    - The window function uses partitioning for distributed top-K selection
    - Caching the ratings DataFrame avoids recomputation during the join

    Args:
        ratings_df: Spark DataFrame with [userId, movieId, rating]
        max_neighbors: Maximum similar items to keep per item
        min_co_raters: Minimum shared users for a pair to be considered

    Returns:
        DataFrame with columns [item_i, item_j, similarity, n_common]
    """
    print("\n  🔄 Step 1/4: Computing item norms...")
    start_time = time.time()

    # Cache the ratings DataFrame — it's used multiple times
    # Big Data Concept: PERSIST stores the DataFrame in memory (or disk)
    # across Spark jobs, avoiding recomputation of the lineage DAG
    ratings_df = ratings_df.select("userId", "movieId", "rating").cache()
    ratings_df.count()  # Force cache materialization

    # Pre-compute L2 norms for each item: ||item|| = √(Σ rating²)
    item_norms = (
        ratings_df
        .groupBy("movieId")
        .agg(F.sqrt(F.sum(F.col("rating") ** 2)).alias("norm"))
    )
    item_norms = item_norms.cache()
    item_norms.count()

    elapsed = time.time() - start_time
    print(f"    ✅ Norms computed in {elapsed:.1f}s")

    print("  🔄 Step 2/4: Self-joining for item pairs (this is the heavy shuffle)...")
    start_time = time.time()

    # Self-join: find all (item_i, item_j) pairs rated by the same user
    # This creates the co-occurrence matrix
    # Filter item_i < item_j to avoid duplicates and self-similarity
    ratings_a = ratings_df.alias("a")
    ratings_b = ratings_df.alias("b")

    pairs = (
        ratings_a
        .join(ratings_b, on="userId", how="inner")
        .filter(F.col("a.movieId") < F.col("b.movieId"))
        .select(
            F.col("a.movieId").alias("item_i"),
            F.col("b.movieId").alias("item_j"),
            F.col("a.rating").alias("rating_i"),
            F.col("b.rating").alias("rating_j"),
        )
    )

    elapsed = time.time() - start_time
    print(f"    ✅ Self-join prepared in {elapsed:.1f}s (lazy — actual shuffle happens next)")

    print("  🔄 Step 3/4: Computing cosine similarity (distributed aggregation)...")
    start_time = time.time()

    # Aggregate: compute dot product and count for each item pair
    pair_stats = (
        pairs
        .groupBy("item_i", "item_j")
        .agg(
            F.sum(F.col("rating_i") * F.col("rating_j")).alias("dot_product"),
            F.count("*").alias("n_common"),
        )
        .filter(F.col("n_common") >= min_co_raters)
    )

    # Join with norms and compute cosine similarity
    similarity = (
        pair_stats
        .join(item_norms.withColumnRenamed("movieId", "item_i")
              .withColumnRenamed("norm", "norm_i"), on="item_i")
        .join(item_norms.withColumnRenamed("movieId", "item_j")
              .withColumnRenamed("norm", "norm_j"), on="item_j")
        .withColumn(
            "similarity",
            F.col("dot_product") / (F.col("norm_i") * F.col("norm_j"))
        )
        .select("item_i", "item_j", "similarity", "n_common")
    )

    elapsed = time.time() - start_time
    print(f"    ✅ Similarity computation in {elapsed:.1f}s")

    print("  🔄 Step 4/4: Selecting top-K neighbors per item (window function)...")
    start_time = time.time()

    # Create bidirectional similarities (item_i→item_j AND item_j→item_i)
    sim_forward = similarity.select(
        F.col("item_i").alias("source"),
        F.col("item_j").alias("target"),
        "similarity",
        "n_common",
    )
    sim_reverse = similarity.select(
        F.col("item_j").alias("source"),
        F.col("item_i").alias("target"),
        "similarity",
        "n_common",
    )
    all_similarities = sim_forward.union(sim_reverse)

    # Use a window function to rank neighbors and keep top-K per item
    # Big Data Note: Window functions are distributed — each partition handles
    # its own subset of items, making this scalable
    window = Window.partitionBy("source").orderBy(F.col("similarity").desc())

    top_k_similarities = (
        all_similarities
        .withColumn("rank", F.row_number().over(window))
        .filter(F.col("rank") <= max_neighbors)
        .drop("rank")
        .withColumnRenamed("source", "item_i")
        .withColumnRenamed("target", "item_j")
    )

    elapsed = time.time() - start_time
    print(f"    ✅ Top-K selection in {elapsed:.1f}s")

    # Uncache intermediate DataFrames to free memory
    ratings_df.unpersist()
    item_norms.unpersist()

    return top_k_similarities


def save_model(
    similarity_df: DataFrame,
    item_metadata: dict,
    parquet_path: str = "models/item_similarity.parquet",
    pickle_path: str = "models/item_similarity.pkl",
) -> None:
    """
    Save the similarity model in both Parquet and Pickle formats.

    Parquet: Spark-native columnar format — compressed, splittable, scalable.
    Pickle: Python-native serialization — fast loading for Streamlit serving.

    Args:
        similarity_df: Spark DataFrame with [item_i, item_j, similarity, n_common]
        item_metadata: Dict mapping item_id → {title, genres}
        parquet_path: Path for Parquet output
        pickle_path: Path for Pickle output
    """
    os.makedirs("models", exist_ok=True)

    # ── Save as Parquet (Big Data standard) ──
    print(f"\n  💾 Saving Parquet to {parquet_path}...")
    start_time = time.time()

    similarity_df.coalesce(1).write.mode("overwrite").parquet(parquet_path)

    elapsed = time.time() - start_time
    print(f"    ✅ Parquet saved in {elapsed:.1f}s")

    # ── Convert to Pickle for fast Streamlit loading ──
    print(f"  💾 Saving Pickle to {pickle_path}...")
    start_time = time.time()

    # Collect to driver (okay for models, NOT for raw data)
    pdf = similarity_df.toPandas()

    # Build adjacency dict: {item_id: [(neighbor_id, similarity_score), ...]}
    similarity_matrix: Dict[int, List[Tuple[int, float]]] = {}
    for _, row in pdf.iterrows():
        item_i = int(row["item_i"])
        item_j = int(row["item_j"])
        score = float(row["similarity"])

        if item_i not in similarity_matrix:
            similarity_matrix[item_i] = []
        similarity_matrix[item_i].append((item_j, score))

    # Sort each item's neighbors by similarity (descending)
    for item_id in similarity_matrix:
        similarity_matrix[item_id].sort(key=lambda x: x[1], reverse=True)

    # Save as pickle with metadata
    model_data = {
        "similarity_matrix": similarity_matrix,
        "item_metadata": item_metadata,
        "n_items": len(similarity_matrix),
        "n_pairs": len(pdf),
    }

    with open(pickle_path, "wb") as f:
        pickle.dump(model_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(pickle_path) / (1024 * 1024)
    print(f"    ✅ Pickle saved in {elapsed:.1f}s ({file_size_mb:.1f} MB)")


def run_evaluation(
    similarity_matrix: Dict[int, List[Tuple[int, float]]],
    ratings_path: str,
    n_users: int = 500,
) -> Dict[str, float]:
    """
    Run offline evaluation using Precision@K, Recall@K, NDCG@K.

    Args:
        similarity_matrix: Pre-computed similarity dict
        ratings_path: Path to ratings CSV
        n_users: Number of users to evaluate

    Returns:
        Dictionary of evaluation metrics
    """
    print("\n  📊 Running evaluation...")

    # Load test data as Pandas (evaluation is relatively lightweight)
    test_df = pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )

    evaluator = RecommenderEvaluator()
    results = evaluator.evaluate_model(
        similarity_matrix=similarity_matrix,
        test_data=test_df,
        k=10,
        rating_threshold=4.0,
        n_users_sample=n_users,
    )

    print(evaluator.format_results())
    return results


def main() -> None:
    """Main pipeline entry point."""
    parser = argparse.ArgumentParser(
        description="Amazon CF Recommender — PySpark Offline Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python spark_pipeline.py --sample     # Process sample data (~2 min)
  python spark_pipeline.py --full       # Process full 25M dataset (~15 min)
  python spark_pipeline.py --download   # Download 25M dataset only
        """,
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use sample data (~100K ratings, fast processing)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use full 25M MovieLens dataset (requires download)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the full 25M dataset without processing",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Custom path to ratings.csv",
    )
    parser.add_argument(
        "--max-neighbors",
        type=int,
        default=MAX_SIMILAR_ITEMS,
        help=f"Max similar items per item (default: {MAX_SIMILAR_ITEMS})",
    )

    args = parser.parse_args()

    # ── Header ───────────────────────────────────────────────────────────
    print("=" * 60)
    print("  🛒 Amazon CF Recommender — PySpark Pipeline")
    print("  Big Data Edition")
    print("=" * 60)

    total_start = time.time()

    # ── Step 0: Determine data source ────────────────────────────────────
    if args.download:
        print("\n📥 Downloading MovieLens 25M dataset...")
        download_dataset(target_dir="data", full=True)
        print("\n✅ Download complete! Run with --full to process.")
        return

    if args.data_path:
        ratings_path = args.data_path
        movies_path = os.path.join(os.path.dirname(ratings_path), "movies.csv")
    elif args.full:
        print("\n📥 Checking for full dataset...")
        ratings_path = download_dataset(target_dir="data", full=True)
        movies_path = os.path.join(os.path.dirname(ratings_path), "movies.csv")
    else:
        # Default: sample mode
        print("\n📥 Checking for sample dataset...")
        ratings_path = download_dataset(target_dir="data", full=False)
        movies_path = os.path.join(os.path.dirname(ratings_path), "movies.csv")

    if not os.path.exists(ratings_path):
        print(f"❌ Ratings file not found: {ratings_path}")
        print("   Run: python spark_pipeline.py --download")
        sys.exit(1)

    # ── Step 1: Create Spark Session ─────────────────────────────────────
    print("\n⚡ Step 1: Creating Spark session...")
    spark = create_spark_session(
        app_name="AmazonCFRecommender-Pipeline",
        driver_memory="4g" if args.full else "2g",
        shuffle_partitions=200 if args.full else 20,
    )

    spark_info = get_spark_info(spark)
    print(f"  Spark Version: {spark_info['spark_version']}")
    print(f"  Master: {spark_info['master']}")
    print(f"  Parallelism: {spark_info['default_parallelism']} cores")
    print(f"  Spark UI: {spark_info['ui_url']}")

    try:
        # ── Step 2: Load Data ────────────────────────────────────────────
        print("\n📂 Step 2: Loading ratings data into Spark...")
        start = time.time()

        sample_frac = None
        if args.sample or (not args.full and not args.data_path):
            sample_frac = None  # Use whatever dataset was downloaded

        ratings_df = load_ratings_spark(
            spark=spark,
            file_path=ratings_path,
            sample_fraction=sample_frac,
        )

        # Load movie metadata
        item_metadata = {}
        if os.path.exists(movies_path):
            movies_df = load_movies_spark(spark, movies_path)
            movies_pd = movies_df.toPandas()
            for _, row in movies_pd.iterrows():
                item_metadata[int(row["movieId"])] = {
                    "title": row["title"],
                    "genres": row.get("genres", "General"),
                }
            print(f"  📎 Loaded {len(item_metadata):,} movie titles")

        print(f"  ⏱️  Loaded in {time.time() - start:.1f}s")

        # ── Step 3: Dataset Statistics ───────────────────────────────────
        print("\n📊 Step 3: Computing dataset statistics...")
        stats = get_dataset_stats(ratings_df)
        print(f"  Total Ratings: {stats['total_ratings']:,}")
        print(f"  Unique Users:  {stats['n_users']:,}")
        print(f"  Unique Items:  {stats['n_items']:,}")
        print(f"  Sparsity:      {stats['sparsity_pct']}")
        print(f"  Mean Rating:   {stats['mean_rating']}")

        # ── Step 4: Filter Sparse Data ───────────────────────────────────
        print("\n🔍 Step 4: Filtering sparse data...")
        ratings_df = filter_sparse_data(
            ratings_df,
            min_item_ratings=MIN_RATINGS_PER_ITEM if args.full else 5,
            min_user_ratings=MIN_RATINGS_PER_USER if args.full else 2,
        )

        # ── Step 5: Compute Cosine Similarity ────────────────────────────
        print("\n🧮 Step 5: Computing item-item cosine similarity (PySpark)...")
        print("  💡 Monitor progress at http://localhost:4040")
        start = time.time()

        similarity_df = compute_cosine_similarity(
            ratings_df=ratings_df,
            max_neighbors=args.max_neighbors,
            min_co_raters=MIN_CO_RATERS if args.full else 2,
        )

        # Force materialization and count results
        n_pairs = similarity_df.count()
        elapsed = time.time() - start
        print(f"\n  ✅ Computed {n_pairs:,} similarity pairs in {elapsed:.1f}s")

        # ── Step 6: Save Model ───────────────────────────────────────────
        print("\n💾 Step 6: Saving model...")
        save_model(
            similarity_df=similarity_df,
            item_metadata=item_metadata,
            parquet_path="models/item_similarity.parquet",
            pickle_path="models/item_similarity.pkl",
        )

        # ── Step 7: Evaluation ───────────────────────────────────────────
        print("\n📊 Step 7: Evaluating model quality...")
        # Load the pickle model for evaluation
        with open("models/item_similarity.pkl", "rb") as f:
            model_data = pickle.load(f)

        eval_results = run_evaluation(
            similarity_matrix=model_data["similarity_matrix"],
            ratings_path=ratings_path,
            n_users=200 if args.sample else 500,
        )

        # Save evaluation results
        eval_df = pd.DataFrame([eval_results])
        eval_df.to_csv("models/evaluation_results.csv", index=False)
        print("  💾 Evaluation results saved to models/evaluation_results.csv")

    finally:
        # ── Cleanup ──────────────────────────────────────────────────────
        spark.stop()

    # ── Summary ──────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"  ✅ Pipeline completed in {total_elapsed:.1f}s")
    print("  📁 Model saved to: models/")
    print("  🚀 Next: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
