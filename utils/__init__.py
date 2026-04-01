"""
Amazon CF Recommender — Big Data Edition
Utils Package

This package contains utility modules for the recommendation engine:
- spark_session: Spark session factory with optimized configuration
- data_loader: Data loading and preprocessing utilities
- recommender: ItemBasedCF class for serving recommendations
- evaluator: Precision@K, Recall@K, and other evaluation metrics
"""

from utils.recommender import ItemBasedCF
from utils.evaluator import RecommenderEvaluator

__all__ = ["ItemBasedCF", "RecommenderEvaluator"]
