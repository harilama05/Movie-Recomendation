"""Content and cluster based recommendations with explicit ranking components."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.data import Dataset
from movie_recommender.features import build_features


@dataclass(frozen=True)
class RankingWeights:
    similarity: float = 0.55
    cluster: float = 0.20
    quality: float = 0.20
    popularity: float = 0.05

    def __post_init__(self):
        values = np.array([self.similarity, self.cluster, self.quality, self.popularity])
        if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise ValueError("Ranking weights must be finite, nonnegative, and sum to > 0")


class MovieRecommender:
    """Train once, recommend for arbitrary user IDs, including unknown users.

    The API expects validated Dataset objects (normally returned by load_dataset).
    Scores are ranking signals in [0, 1], not predicted star ratings.
    """

    def __init__(self, n_clusters=4, random_state=42, liked_threshold=4.0):
        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")
        if not 0.5 <= liked_threshold <= 5:
            raise ValueError("liked_threshold must be between 0.5 and 5")
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.liked_threshold = liked_threshold

    def fit(self, data: Dataset):
        if self.n_clusters > len(data.movies):
            raise ValueError("n_clusters cannot exceed the number of movies")
        self.features_, tags = build_features(data)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=10, random_state=self.random_state
        ).fit(self.features_)
        self.catalog_ = data.movies.copy().reset_index(drop=True)
        self.catalog_["cluster"] = self.kmeans_.labels_
        self.catalog_["tags"] = tags.to_numpy()
        self.ratings_ = data.ratings.copy()
        stats = self.ratings_.groupby("movieId")["rating"].agg(["mean", "count"])
        self.catalog_["average_rating"] = self.catalog_["movieId"].map(stats["mean"]).fillna(0)
        self.catalog_["rating_count"] = (
            self.catalog_["movieId"].map(stats["count"]).fillna(0).astype(int)
        )
        # Bayesian shrinkage reduces the influence of movies with very few ratings.
        global_mean = float(self.ratings_["rating"].mean())
        counts = self.catalog_["rating_count"]
        prior = max(float(stats["count"].median()), 1.0)
        self.catalog_["quality"] = (
            (counts * self.catalog_["average_rating"] + prior * global_mean) / (counts + prior) / 5
        )
        self.catalog_["popularity"] = np.log1p(counts) / max(float(np.log1p(counts.max())), 1)
        self.movie_rows_ = pd.Series(self.catalog_.index, index=self.catalog_["movieId"])
        # Group indices avoid scanning the entire ratings table for each request.
        self.user_rows_ = self.ratings_.groupby("userId", sort=False).indices
        return self

    def _check_fitted(self):
        if not hasattr(self, "catalog_"):
            raise ValueError("Model is not trained; call fit() or load() first")

    def recommend(self, user_id: int, top_n=10, weights=None, use_wordnet=False):
        self._check_fitted()
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        weights = weights or RankingWeights()
        history = self.ratings_.iloc[self.user_rows_.get(user_id, [])]
        liked = history[history["rating"] >= self.liked_threshold]
        # Users without high ratings still have a usable preference history.
        preferred = liked if not liked.empty else history
        similarity = np.zeros(len(self.catalog_))
        affinity = np.zeros(len(self.catalog_))
        if not preferred.empty:
            rows = self.movie_rows_.loc[preferred["movieId"]].to_numpy(dtype=int)
            strengths = preferred["rating"].to_numpy()
            profile = np.asarray(self.features_[rows].multiply(strengths[:, None]).sum(axis=0))
            similarity = cosine_similarity(self.features_, profile).ravel().clip(0, 1)
            cluster_counts = np.bincount(
                self.catalog_.iloc[rows]["cluster"], weights=strengths, minlength=self.n_clusters
            )
            affinity = cluster_counts[self.catalog_["cluster"]] / cluster_counts.sum()
            reason = "liked-history" if not liked.empty else "rated-history"
        else:
            reason = "popular-fallback"

        candidates = self.catalog_.copy()
        candidates["similarity"] = similarity
        candidates["cluster_affinity"] = affinity
        candidates = candidates[~candidates["movieId"].isin(history["movieId"])].copy()
        if use_wordnet:
            from movie_recommender.semantic import wordnet_scores

            rows = self.movie_rows_.reindex(preferred["movieId"]).dropna().astype(int)
            user_tags = " ".join(self.catalog_.iloc[rows]["tags"])
            semantic = wordnet_scores(candidates["tags"].tolist(), user_tags)
            candidates["similarity"] = 0.5 * candidates["similarity"] + 0.5 * semantic
        if preferred.empty:
            # Cold start uses quality/popularity even if callers zero those weights.
            candidates["score"] = 0.8 * candidates["quality"] + 0.2 * candidates["popularity"]
        else:
            total = weights.similarity + weights.cluster + weights.quality + weights.popularity
            candidates["score"] = (
                weights.similarity * candidates["similarity"]
                + weights.cluster * candidates["cluster_affinity"]
                + weights.quality * candidates["quality"]
                + weights.popularity * candidates["popularity"]
            ) / total
        candidates["reason"] = reason
        columns = [
            "movieId",
            "title",
            "genres",
            "cluster",
            "score",
            "similarity",
            "cluster_affinity",
            "quality",
            "popularity",
            "average_rating",
            "rating_count",
            "tags",
            "reason",
        ]
        return (
            candidates.sort_values(
                ["score", "rating_count", "movieId"], ascending=[False, False, True]
            )
            .head(top_n)[columns]
            .reset_index(drop=True)
        )

    def save(self, path: str | Path):
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: str | Path):
        """Load a trusted local artifact. Joblib must never load untrusted files."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Artifact is not a MovieRecommender")
        model._check_fitted()
        return model
