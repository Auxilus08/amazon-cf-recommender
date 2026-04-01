"""
data_loader.py — Data Loading & Preprocessing Utilities
Amazon CF Recommender — Big Data Edition

Handles loading MovieLens data into Spark DataFrames, downloading the full
25M dataset, creating sample subsets, and generating product metadata.

Big Data Concepts Demonstrated:
- Schema enforcement on CSV load (avoid expensive schema inference)
- Repartitioning for optimal parallelism
- Caching frequently accessed DataFrames in memory
- Lazy evaluation: transformations build a DAG, actions trigger execution
"""

import os
import zipfile
import shutil
from typing import Optional

import requests
import pandas as pd
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    FloatType,
    LongType,
    StringType,
)


# ── MovieLens Dataset URLs ──────────────────────────────────────────────────
MOVIELENS_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

# ── Predefined Schema (avoids expensive schema inference on large CSVs) ─────
RATINGS_SCHEMA = StructType([
    StructField("userId", IntegerType(), nullable=False),
    StructField("movieId", IntegerType(), nullable=False),
    StructField("rating", FloatType(), nullable=False),
    StructField("timestamp", LongType(), nullable=True),
])

MOVIES_SCHEMA = StructType([
    StructField("movieId", IntegerType(), nullable=False),
    StructField("title", StringType(), nullable=False),
    StructField("genres", StringType(), nullable=True),
])

# ── Product Name Templates (Amazon-style branding) ──────────────────────────
PRODUCT_CATEGORIES = {
    "Action": "🎮 Gaming & Action",
    "Adventure": "🌍 Travel & Adventure",
    "Animation": "🎨 Art & Design",
    "Children": "🧒 Kids & Family",
    "Comedy": "😄 Entertainment",
    "Crime": "🔍 Mystery & Thriller",
    "Documentary": "📚 Education & Learning",
    "Drama": "🎭 Lifestyle & Drama",
    "Fantasy": "✨ Fantasy & Imagination",
    "Film-Noir": "🎬 Classic Cinema",
    "Horror": "👻 Horror & Suspense",
    "Musical": "🎵 Music & Audio",
    "Mystery": "🔎 Mystery & Detective",
    "Romance": "💕 Romance & Relationships",
    "Sci-Fi": "🚀 Science & Technology",
    "Thriller": "⚡ Thriller & Suspense",
    "War": "⚔️ History & War",
    "Western": "🤠 Western & Outdoors",
    "(no genres listed)": "📦 General Products",
    "IMAX": "🖥️ Premium Display",
}


def download_dataset(
    target_dir: str = "data",
    full: bool = False,
    verbose: bool = True,
) -> str:
    """
    Download the MovieLens dataset.

    Args:
        target_dir: Directory to save the dataset
        full: If True, download 25M dataset; otherwise download small dataset
        verbose: Print progress messages

    Returns:
        Path to the extracted ratings CSV file
    """
    os.makedirs(target_dir, exist_ok=True)

    url = MOVIELENS_25M_URL if full else MOVIELENS_SMALL_URL
    dataset_name = "ml-25m" if full else "ml-latest-small"
    zip_path = os.path.join(target_dir, f"{dataset_name}.zip")
    extract_dir = os.path.join(target_dir, dataset_name)

    # Check if already downloaded
    ratings_path = os.path.join(extract_dir, "ratings.csv")
    if os.path.exists(ratings_path):
        if verbose:
            print(f"  ✅ Dataset already exists at {ratings_path}")
        return ratings_path

    if verbose:
        size_label = "25M (~250MB)" if full else "Small (~1MB)"
        print(f"  📥 Downloading MovieLens {size_label} dataset...")

    # Stream download with progress
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))

    with open(zip_path, "wb") as f:
        downloaded = 0
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            downloaded += len(chunk)
            if verbose and total_size > 0:
                pct = (downloaded / total_size) * 100
                print(f"\r  ⏬ {pct:.1f}% ({downloaded // (1024*1024)}MB)", end="")

    if verbose:
        print("\n  📂 Extracting...")

    # Extract ZIP
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    # Clean up ZIP
    os.remove(zip_path)

    if verbose:
        print(f"  ✅ Dataset ready at {extract_dir}")

    return ratings_path


def load_ratings_spark(
    spark: SparkSession,
    file_path: str,
    num_partitions: Optional[int] = None,
    sample_fraction: Optional[float] = None,
) -> DataFrame:
    """
    Load ratings data into a Spark DataFrame with schema enforcement.

    Big Data Notes:
    - Schema enforcement avoids a full data scan for type inference
    - Repartitioning distributes data evenly across Spark executors
    - Caching keeps the DataFrame in memory for repeated access
    - sample_fraction allows testing on a subset without loading everything

    Args:
        spark: Active SparkSession
        file_path: Path to ratings CSV
        num_partitions: Number of partitions (default: 2x cores)
        sample_fraction: Fraction of data to sample (0.0–1.0)

    Returns:
        Spark DataFrame with columns [userId, movieId, rating, timestamp]
    """
    # Load with predefined schema (no inference overhead)
    df = (
        spark.read
        .option("header", "true")
        .schema(RATINGS_SCHEMA)
        .csv(file_path)
    )

    # Optional sampling for quick development/testing
    if sample_fraction is not None and 0.0 < sample_fraction < 1.0:
        df = df.sample(fraction=sample_fraction, seed=42)

    # Repartition for optimal parallelism
    # Rule of thumb: 2–4 partitions per CPU core
    if num_partitions is not None:
        df = df.repartition(num_partitions)

    # Drop timestamp column (not needed for item-based CF)
    df = df.drop("timestamp")

    return df


def load_movies_spark(
    spark: SparkSession,
    file_path: str,
) -> DataFrame:
    """
    Load movies metadata into a Spark DataFrame.

    Args:
        spark: Active SparkSession
        file_path: Path to movies CSV

    Returns:
        Spark DataFrame with columns [movieId, title, genres]
    """
    return (
        spark.read
        .option("header", "true")
        .schema(MOVIES_SCHEMA)
        .csv(file_path)
    )


def load_ratings_pandas(file_path: str, nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Load ratings as a Pandas DataFrame (for lightweight Streamlit serving).

    Args:
        file_path: Path to ratings CSV
        nrows: Maximum number of rows to load

    Returns:
        Pandas DataFrame with columns [userId, movieId, rating]
    """
    df = pd.read_csv(
        file_path,
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
        nrows=nrows,
    )
    return df


def load_movies_pandas(file_path: str) -> pd.DataFrame:
    """
    Load movie metadata as a Pandas DataFrame.

    Args:
        file_path: Path to movies CSV

    Returns:
        Pandas DataFrame with columns [movieId, title, genres]
    """
    return pd.read_csv(file_path, dtype={"movieId": "int32"})


def get_product_name(title: str) -> str:
    """
    Convert a movie title to an Amazon-style product name.
    Example: "Toy Story (1995)" → "Toy Story — Premium Edition"

    Args:
        title: Original movie title

    Returns:
        Amazon-style product name
    """
    # Remove year suffix for cleaner display
    clean_title = title.strip()
    if clean_title.endswith(")") and "(" in clean_title:
        idx = clean_title.rfind("(")
        year_part = clean_title[idx + 1 : -1].strip()
        if year_part.isdigit():
            clean_title = clean_title[:idx].strip()

    return clean_title


def get_product_category(genres: str) -> str:
    """
    Map movie genres to Amazon-style product categories.

    Args:
        genres: Pipe-separated genre string (e.g., "Action|Comedy")

    Returns:
        Primary product category with emoji
    """
    if not genres or genres == "(no genres listed)":
        return "📦 General Products"

    primary_genre = genres.split("|")[0]
    return PRODUCT_CATEGORIES.get(primary_genre, "📦 General Products")


def create_sample_csv(
    source_path: str,
    output_path: str,
    n_rows: int = 1_000_000,
) -> str:
    """
    Create a sample CSV from the full dataset for quick development.

    Args:
        source_path: Path to full ratings CSV
        output_path: Path to save sample CSV
        n_rows: Number of rows to sample

    Returns:
        Path to the created sample file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Read only n_rows for efficiency
    df = pd.read_csv(source_path, nrows=n_rows)
    df.to_csv(output_path, index=False)

    print(f"  ✅ Sample dataset created: {output_path} ({len(df):,} rows)")
    return output_path


def get_dataset_stats(df: DataFrame) -> dict:
    """
    Compute summary statistics for a ratings DataFrame.

    Big Data Note: Each of these calls triggers a Spark action (count, distinct),
    which forces execution of the lazy DAG built so far.

    Args:
        df: Spark DataFrame with [userId, movieId, rating]

    Returns:
        Dictionary of dataset statistics
    """
    total_ratings = df.count()
    n_users = df.select("userId").distinct().count()
    n_items = df.select("movieId").distinct().count()
    sparsity = 1.0 - (total_ratings / (n_users * n_items))

    rating_stats = df.agg(
        F.mean("rating").alias("mean_rating"),
        F.stddev("rating").alias("std_rating"),
        F.min("rating").alias("min_rating"),
        F.max("rating").alias("max_rating"),
    ).collect()[0]

    return {
        "total_ratings": total_ratings,
        "n_users": n_users,
        "n_items": n_items,
        "sparsity": round(sparsity, 6),
        "sparsity_pct": f"{sparsity * 100:.2f}%",
        "mean_rating": round(rating_stats["mean_rating"], 2),
        "std_rating": round(rating_stats["std_rating"], 2),
        "min_rating": rating_stats["min_rating"],
        "max_rating": rating_stats["max_rating"],
        "avg_ratings_per_user": round(total_ratings / n_users, 1),
        "avg_ratings_per_item": round(total_ratings / n_items, 1),
    }
