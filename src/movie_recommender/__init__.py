"""Movie recommendations derived from the original research notebook."""

from movie_recommender.data import Dataset, load_dataset
from movie_recommender.model import MovieRecommender, RankingWeights

__all__ = ["Dataset", "MovieRecommender", "RankingWeights", "load_dataset"]
__version__ = "1.0.0"
