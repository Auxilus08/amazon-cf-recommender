"""
evaluator.py — Recommendation Quality Evaluator
Amazon CF Recommender — Big Data Edition

Computes standard recommendation system evaluation metrics:
- Precision@K: Of the K recommended items, how many are relevant?
- Recall@K: Of all relevant items, how many appear in the top K?
- NDCG@K: Normalized Discounted Cumulative Gain (ranking quality)
- Coverage: What fraction of items can be recommended?
- RMSE: Root Mean Square Error of predicted vs actual ratings

Big Data Concepts:
- These metrics can be computed distributedly using PySpark (see spark_evaluate)
- Train/test split is done at the user-interaction level, not random rows
- We use temporal splitting (latest ratings as test) to simulate real-world usage
"""

from typing import Dict, List, Tuple, Optional, Set
import math

import numpy as np
import pandas as pd


class RecommenderEvaluator:
    """
    Evaluator for collaborative filtering recommendation quality.

    Supports both offline evaluation (pre-computed predictions) and
    live evaluation against a test set.
    """

    def __init__(self) -> None:
        """Initialize evaluator with empty results."""
        self.results: Dict[str, float] = {}

    @staticmethod
    def precision_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int = 10,
    ) -> float:
        """
        Precision@K — What fraction of top-K recommendations are relevant?

        Formula: Precision@K = |{recommended ∩ relevant}| / K

        A relevant item is one the user actually rated >= 4.0 in the test set.

        Args:
            recommended: Ordered list of recommended item IDs
            relevant: Set of item IDs the user actually liked (rating >= threshold)
            k: Number of top recommendations to evaluate

        Returns:
            Precision score between 0.0 and 1.0
        """
        if k <= 0:
            return 0.0

        top_k = recommended[:k]
        hits = len(set(top_k) & relevant)
        return hits / k

    @staticmethod
    def recall_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int = 10,
    ) -> float:
        """
        Recall@K — What fraction of relevant items appear in top-K?

        Formula: Recall@K = |{recommended ∩ relevant}| / |relevant|

        Args:
            recommended: Ordered list of recommended item IDs
            relevant: Set of item IDs the user actually liked
            k: Number of top recommendations to evaluate

        Returns:
            Recall score between 0.0 and 1.0
        """
        if not relevant:
            return 0.0

        top_k = recommended[:k]
        hits = len(set(top_k) & relevant)
        return hits / len(relevant)

    @staticmethod
    def ndcg_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int = 10,
    ) -> float:
        """
        NDCG@K — Normalized Discounted Cumulative Gain.

        Measures ranking quality: are relevant items ranked higher?
        Gain is discounted logarithmically based on position.

        Formula:
            DCG@K = Σ (rel_i / log2(i + 1)) for i in 1..K
            NDCG@K = DCG@K / IDCG@K

        where IDCG@K is the DCG of the ideal ranking.

        Args:
            recommended: Ordered list of recommended item IDs
            relevant: Set of relevant item IDs
            k: Cutoff for evaluation

        Returns:
            NDCG score between 0.0 and 1.0
        """
        if not relevant or k <= 0:
            return 0.0

        top_k = recommended[:k]

        # Compute DCG
        dcg = 0.0
        for i, item in enumerate(top_k):
            if item in relevant:
                dcg += 1.0 / math.log2(i + 2)  # +2 because position is 1-indexed

        # Compute ideal DCG (all relevant items at the top)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def rmse(
        predictions: List[Tuple[float, float]],
    ) -> float:
        """
        Root Mean Square Error between predicted and actual ratings.

        Formula: RMSE = √(Σ(predicted - actual)² / N)

        Args:
            predictions: List of (predicted_rating, actual_rating) tuples

        Returns:
            RMSE value (lower is better)
        """
        if not predictions:
            return 0.0

        squared_errors = [(pred - actual) ** 2 for pred, actual in predictions]
        return math.sqrt(sum(squared_errors) / len(squared_errors))

    @staticmethod
    def coverage(
        all_recommended: Set[int],
        total_items: int,
    ) -> float:
        """
        Catalog Coverage — What fraction of the item catalog can be recommended?

        High coverage means the recommender doesn't just recommend popular items.
        Low coverage indicates a "popularity bias" problem.

        Args:
            all_recommended: Set of all item IDs ever recommended
            total_items: Total number of items in the catalog

        Returns:
            Coverage ratio between 0.0 and 1.0
        """
        if total_items == 0:
            return 0.0
        return len(all_recommended) / total_items

    def evaluate_model(
        self,
        similarity_matrix: Dict[int, List[Tuple[int, float]]],
        test_data: pd.DataFrame,
        k: int = 10,
        rating_threshold: float = 4.0,
        n_users_sample: int = 500,
    ) -> Dict[str, float]:
        """
        Run full evaluation pipeline on a test dataset.

        Evaluation Process:
        1. For each user in the test set, split their ratings into observed and held-out
        2. Use observed ratings + similarity matrix to generate recommendations
        3. Compute Precision@K, Recall@K, NDCG@K against held-out items
        4. Average across all evaluated users

        Args:
            similarity_matrix: Pre-computed {item: [(similar_item, score), ...]}
            test_data: DataFrame with columns [userId, movieId, rating]
            k: Number of recommendations to evaluate
            rating_threshold: Minimum rating to consider an item "relevant"
            n_users_sample: Number of users to evaluate (sampling for speed)

        Returns:
            Dictionary of averaged metrics
        """
        # Group test ratings by user
        user_groups = test_data.groupby("userId")
        user_ids = list(user_groups.groups.keys())

        # Sample users for faster evaluation
        if len(user_ids) > n_users_sample:
            rng = np.random.RandomState(42)
            user_ids = rng.choice(user_ids, size=n_users_sample, replace=False).tolist()

        precisions = []
        recalls = []
        ndcgs = []
        all_recommended_items: Set[int] = set()

        for user_id in user_ids:
            user_data = user_groups.get_group(user_id)

            if len(user_data) < 3:
                continue

            # Use first 70% as "observed", last 30% as "held-out"
            split_idx = int(len(user_data) * 0.7)
            observed = user_data.iloc[:split_idx]
            held_out = user_data.iloc[split_idx:]

            # Relevant items = held-out items with rating >= threshold
            relevant = set(
                held_out[held_out["rating"] >= rating_threshold]["movieId"].tolist()
            )

            if not relevant:
                continue

            # Generate recommendations from observed ratings
            candidate_scores: Dict[int, float] = {}
            observed_items = set(observed["movieId"].tolist())

            for _, row in observed.iterrows():
                item_id = int(row["movieId"])
                rating = float(row["rating"])

                if item_id not in similarity_matrix:
                    continue

                for sim_item, sim_score in similarity_matrix[item_id]:
                    if sim_item in observed_items:
                        continue
                    if sim_item not in candidate_scores:
                        candidate_scores[sim_item] = 0.0
                    candidate_scores[sim_item] += sim_score * rating

            # Rank candidates
            recommended = sorted(
                candidate_scores.keys(),
                key=lambda x: candidate_scores[x],
                reverse=True,
            )

            # Compute metrics
            precisions.append(self.precision_at_k(recommended, relevant, k))
            recalls.append(self.recall_at_k(recommended, relevant, k))
            ndcgs.append(self.ndcg_at_k(recommended, relevant, k))
            all_recommended_items.update(recommended[:k])

        total_items = test_data["movieId"].nunique()

        self.results = {
            f"precision@{k}": round(np.mean(precisions), 4) if precisions else 0.0,
            f"recall@{k}": round(np.mean(recalls), 4) if recalls else 0.0,
            f"ndcg@{k}": round(np.mean(ndcgs), 4) if ndcgs else 0.0,
            "coverage": round(self.coverage(all_recommended_items, total_items), 4),
            "n_users_evaluated": len(precisions),
        }

        return self.results

    def format_results(self) -> str:
        """Format evaluation results as a readable string."""
        if not self.results:
            return "No evaluation results available. Run evaluate_model() first."

        lines = ["📊 Evaluation Results", "=" * 40]
        for metric, value in self.results.items():
            if isinstance(value, float):
                lines.append(f"  {metric:>20s}: {value:.4f}")
            else:
                lines.append(f"  {metric:>20s}: {value}")
        lines.append("=" * 40)

        return "\n".join(lines)
