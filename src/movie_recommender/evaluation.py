"""Seeded leave-one-positive-out evaluation with a popularity baseline."""

import numpy as np

from movie_recommender.data import Dataset
from movie_recommender.model import MovieRecommender


def evaluate(data: Dataset, top_n=10, n_clusters=4, random_state=42, max_users=1000):
    if top_n < 1 or max_users < 1:
        raise ValueError("top_n and max_users must be positive")
    ratings = data.ratings.reset_index(drop=True)
    sizes = ratings.groupby("userId").size()
    positives = ratings[(ratings["rating"] >= 4) & ratings["userId"].isin(sizes[sizes >= 2].index)]
    if positives.empty:
        raise ValueError("Evaluation requires users with >= 2 ratings and >= 1 rating of 4+")
    rng = np.random.default_rng(random_state)
    users = np.sort(positives["userId"].unique())
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    groups = positives.groupby("userId").indices
    held_indices = [int(positives.index[rng.choice(groups[user])]) for user in users]
    held = ratings.loc[held_indices]
    training = ratings.drop(held_indices).reset_index(drop=True)
    # Only tags attached to training user/movie pairs enter the model.
    tags = data.tags.merge(training[["userId", "movieId"]], on=["userId", "movieId"])
    # Genome is intentionally excluded: its relevance was learned using full-corpus feedback.
    train_data = Dataset(data.movies.copy(), training, tags)
    model = MovieRecommender(n_clusters, random_state).fit(train_data)
    counts = training.groupby("movieId").size()
    baseline = (
        data.movies[["movieId"]]
        .assign(count=data.movies["movieId"].map(counts).fillna(0))
        .sort_values(["count", "movieId"], ascending=[False, True])
    )
    scores = {"model": [], "popularity_baseline": []}
    recommended = set()
    histories = training.groupby("userId")["movieId"].agg(set)
    for row in held.itertuples():
        predictions = model.recommend(int(row.userId), top_n)["movieId"].tolist()
        recommended.update(predictions)
        popular = baseline[~baseline["movieId"].isin(histories.loc[row.userId])]["movieId"]
        for name, ranking in (
            ("model", predictions),
            ("popularity_baseline", popular.head(top_n).tolist()),
        ):
            rank = ranking.index(row.movieId) + 1 if row.movieId in ranking else None
            scores[name].append(
                (
                    float(rank is not None),
                    1 / np.log2(rank + 1) if rank else 0.0,
                    1 / rank if rank else 0.0,
                )
            )
    result = {
        "protocol": "seeded leave-one-positive-out; full unseen catalog; genome excluded",
        "seed": random_state,
        "k": top_n,
        "evaluated_users": len(held),
        "train_ratings": len(training),
        "catalog_size": len(data.movies),
        "catalog_coverage": len(recommended) / len(data.movies),
    }
    for name, values in scores.items():
        hit, ndcg, mrr = np.mean(values, axis=0)
        result[name] = {
            "hit_rate": float(hit),
            "recall": float(hit),
            "precision": float(hit / top_n),
            "ndcg": float(ndcg),
            "mrr": float(mrr),
        }
    return result
