"""
recommender.py — Item-Based Collaborative Filtering Engine
Amazon CF Recommender — Big Data Edition

This module implements the ItemBasedCF class that:
1. Loads pre-computed item-item similarity matrix (built offline by PySpark)
2. Serves fast recommendations using in-memory similarity lookups
3. Supports both Parquet (Spark native) and Pickle (fast Python) model formats

Big Data Architecture Pattern:
- OFFLINE: Heavy computation (cosine similarity on millions of item pairs) done via PySpark
- ONLINE: Lightweight serving layer loads pre-computed model for sub-second responses
- This separation is how Amazon, Netflix, and Spotify serve recommendations at scale

Algorithm: Item-Based Collaborative Filtering (Amazon's approach)
- For a given item, find the K most similar items based on cosine similarity
- For a given user, aggregate similarities across their rated items to rank candidates
"""

import os
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering Recommender.

    Loads a pre-computed item-item similarity matrix and serves recommendations.
    The similarity matrix is built offline by the PySpark pipeline (spark_pipeline.py).

    Usage:
        recommender = ItemBasedCF()
        recommender.load_model("models/item_similarity.pkl")
        recs = recommender.recommend_for_item(item_id=1, top_n=10)
    """

    def __init__(self) -> None:
        """Initialize the recommender with empty state."""
        # Core similarity data: {item_id: [(similar_item_id, score), ...]}
        self.similarity_matrix: Dict[int, List[Tuple[int, float]]] = {}
        # Item metadata: {item_id: {"title": ..., "genres": ..., "avg_rating": ...}}
        self.item_metadata: Dict[int, dict] = {}
        # Reverse index for search: {lowercase_title: item_id}
        self.title_index: Dict[str, int] = {}
        # Model stats
        self.n_items: int = 0
        self.n_pairs: int = 0
        self.model_loaded: bool = False

    def load_model(
        self,
        pickle_path: str = "models/item_similarity.pkl",
        parquet_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
    ) -> None:
        """
        Load the pre-computed similarity model.

        Supports two formats:
        1. Pickle (.pkl) — Fast Python-native loading, ideal for Streamlit
        2. Parquet (.parquet) — Spark-native format, can be read back into Spark

        Args:
            pickle_path: Path to the pickle model file
            parquet_path: Path to the Parquet directory (alternative)
            metadata_path: Path to item metadata CSV
        """
        if os.path.exists(pickle_path):
            self._load_from_pickle(pickle_path)
        elif parquet_path and os.path.exists(parquet_path):
            self._load_from_parquet(parquet_path)
        else:
            raise FileNotFoundError(
                f"Model not found at {pickle_path}. "
                "Run 'python spark_pipeline.py --sample' first to generate the model."
            )

        # Load item metadata if available
        if metadata_path and os.path.exists(metadata_path):
            self._load_metadata(metadata_path)

        self.model_loaded = True

    def _load_from_pickle(self, path: str) -> None:
        """Load similarity matrix from pickle file."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.similarity_matrix = data.get("similarity_matrix", {})
        self.item_metadata = data.get("item_metadata", {})
        self.n_items = data.get("n_items", len(self.similarity_matrix))
        self.n_pairs = data.get("n_pairs", 0)

        # Build reverse title index for search
        self._build_title_index()

    def _load_from_parquet(self, path: str) -> None:
        """
        Load similarity matrix from Parquet format using Pandas.

        Big Data Note: Parquet is a columnar storage format designed for
        analytics workloads. It offers excellent compression and predicate
        pushdown for efficient reads. Here we use PyArrow to read it
        without needing a Spark session.
        """
        df = pd.read_parquet(path)

        # Convert DataFrame rows to similarity dictionary
        self.similarity_matrix = {}
        for _, row in df.iterrows():
            item_i = int(row["item_i"])
            item_j = int(row["item_j"])
            score = float(row["similarity"])

            if item_i not in self.similarity_matrix:
                self.similarity_matrix[item_i] = []
            self.similarity_matrix[item_i].append((item_j, score))

            if item_j not in self.similarity_matrix:
                self.similarity_matrix[item_j] = []
            self.similarity_matrix[item_j].append((item_i, score))

        # Sort by similarity score descending
        for item_id in self.similarity_matrix:
            self.similarity_matrix[item_id].sort(key=lambda x: x[1], reverse=True)

        self.n_items = len(self.similarity_matrix)
        self.n_pairs = len(df)

    def _load_metadata(self, path: str) -> None:
        """Load item metadata from CSV."""
        df = pd.read_csv(path, dtype={"movieId": "int32"})
        for _, row in df.iterrows():
            item_id = int(row["movieId"])
            self.item_metadata[item_id] = {
                "title": row.get("title", f"Product #{item_id}"),
                "genres": row.get("genres", "General"),
            }
        self._build_title_index()

    def _build_title_index(self) -> None:
        """Build reverse index mapping lowercase titles to item IDs."""
        self.title_index = {}
        for item_id, meta in self.item_metadata.items():
            title = meta.get("title", "").lower()
            self.title_index[title] = item_id

    def recommend_for_item(
        self,
        item_id: int,
        top_n: int = 10,
    ) -> List[Dict]:
        """
        Get top-N most similar items for a given item.

        This is the core of "Customers who bought X also bought..."
        Returns items sorted by cosine similarity score.

        Args:
            item_id: The source item ID
            top_n: Number of recommendations to return

        Returns:
            List of dicts with keys: item_id, title, similarity, category
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if item_id not in self.similarity_matrix:
            return []

        similar_items = self.similarity_matrix[item_id][:top_n]

        results = []
        for sim_item_id, score in similar_items:
            meta = self.item_metadata.get(sim_item_id, {})
            results.append({
                "item_id": sim_item_id,
                "title": meta.get("title", f"Product #{sim_item_id}"),
                "similarity": round(score, 4),
                "genres": meta.get("genres", "General"),
            })

        return results

    def recommend_for_user(
        self,
        user_ratings: Dict[int, float],
        top_n: int = 10,
        exclude_rated: bool = True,
    ) -> List[Dict]:
        """
        Generate personalized recommendations for a user based on their rating history.

        Algorithm (Amazon-style weighted aggregation):
        For each candidate item, compute a weighted score:
            score(candidate) = Σ sim(candidate, rated_item) × user_rating(rated_item)
        Then rank candidates by score and return top-N.

        Args:
            user_ratings: Dict mapping item_id → rating (e.g., {1: 5.0, 50: 3.5})
            top_n: Number of recommendations
            exclude_rated: Whether to exclude items the user already rated

        Returns:
            List of recommendation dicts sorted by predicted score
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        candidate_scores: Dict[int, float] = {}
        candidate_counts: Dict[int, int] = {}

        for rated_item, rating in user_ratings.items():
            if rated_item not in self.similarity_matrix:
                continue

            for sim_item, sim_score in self.similarity_matrix[rated_item]:
                if exclude_rated and sim_item in user_ratings:
                    continue

                if sim_item not in candidate_scores:
                    candidate_scores[sim_item] = 0.0
                    candidate_counts[sim_item] = 0

                candidate_scores[sim_item] += sim_score * rating
                candidate_counts[sim_item] += 1

        # Normalize scores by count for fairness
        for item_id in candidate_scores:
            if candidate_counts[item_id] > 0:
                candidate_scores[item_id] /= candidate_counts[item_id]

        # Sort by score descending and take top N
        sorted_candidates = sorted(
            candidate_scores.items(), key=lambda x: x[1], reverse=True
        )[:top_n]

        results = []
        for item_id, score in sorted_candidates:
            meta = self.item_metadata.get(item_id, {})
            results.append({
                "item_id": item_id,
                "title": meta.get("title", f"Product #{item_id}"),
                "predicted_score": round(score, 4),
                "genres": meta.get("genres", "General"),
            })

        return results

    def search_items(self, query: str, max_results: int = 20) -> List[Dict]:
        """
        Search for items by title (case-insensitive substring match).

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            List of matching item dicts
        """
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        matches = []
        for item_id, meta in self.item_metadata.items():
            title = meta.get("title", "")
            if query_lower in title.lower():
                matches.append({
                    "item_id": item_id,
                    "title": title,
                    "genres": meta.get("genres", "General"),
                })
                if len(matches) >= max_results:
                    break

        return matches

    def get_popular_items(self, top_n: int = 20) -> List[Dict]:
        """
        Get the most 'connected' items (items with the most similarity links).
        Useful for displaying popular/trending products.

        Args:
            top_n: Number of items to return

        Returns:
            List of popular item dicts
        """
        # Items with the most similarity connections tend to be popular
        item_connections = {
            item_id: len(sims) for item_id, sims in self.similarity_matrix.items()
        }

        sorted_items = sorted(
            item_connections.items(), key=lambda x: x[1], reverse=True
        )[:top_n]

        results = []
        for item_id, conn_count in sorted_items:
            meta = self.item_metadata.get(item_id, {})
            results.append({
                "item_id": item_id,
                "title": meta.get("title", f"Product #{item_id}"),
                "genres": meta.get("genres", "General"),
                "connection_count": conn_count,
            })

        return results

    def get_model_stats(self) -> Dict:
        """Return statistics about the loaded model."""
        return {
            "model_loaded": self.model_loaded,
            "n_items": self.n_items,
            "n_pairs": self.n_pairs,
            "n_items_with_metadata": len(self.item_metadata),
            "avg_neighbors": (
                round(
                    np.mean([len(v) for v in self.similarity_matrix.values()]), 1
                )
                if self.similarity_matrix
                else 0
            ),
        }
