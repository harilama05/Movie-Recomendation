"""Sparse features with independent normalization for genres and tags."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from movie_recommender.data import Dataset


def build_features(data: Dataset):
    movies = data.movies
    genres = movies["genres"].map(
        lambda value: [g for g in value.split("|") if g and g != "(no genres listed)"]
    )
    genre_matrix = MultiLabelBinarizer(sparse_output=True).fit_transform(genres)
    # A constant feature keeps an entirely unclassified catalog trainable.
    if genre_matrix.shape[1] == 0:
        genre_matrix = sparse.csr_matrix(np.ones((len(movies), 1), dtype=np.float32))
    blocks = [normalize(genre_matrix.astype(np.float32))]
    movie_rows = pd.Series(np.arange(len(movies)), index=movies["movieId"])
    tag_text = pd.Series("", index=movies.index, dtype=str)
    if not data.tags.empty:
        grouped = data.tags.groupby("movieId")["tag"].agg(lambda s: " ".join(sorted(set(s))))
        tag_text = movies["movieId"].map(grouped).fillna("")
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, dtype=np.float32)
        # Empty/punctuation-only tags are valid metadata but have no text features.
        if any(vectorizer.build_analyzer()(text) for text in tag_text):
            blocks.append(vectorizer.fit_transform(tag_text))
    if data.genome_scores is not None and not data.genome_scores.empty:
        scores = data.genome_scores
        tag_ids = pd.Index(sorted(data.genome_tags["tagId"].unique()))
        genome = sparse.coo_matrix(
            (
                scores["relevance"].to_numpy(dtype=np.float32),
                (scores["movieId"].map(movie_rows), tag_ids.get_indexer(scores["tagId"])),
            ),
            shape=(len(movies), len(tag_ids)),
            dtype=np.float32,
        ).tocsr()
        blocks.append(normalize(genome))
        top = scores.sort_values("relevance", ascending=False).groupby("movieId").head(3)
        names = data.genome_tags.set_index("tagId")["tag"]
        top = top.assign(tag=top["tagId"].map(names))
        descriptions = top.groupby("movieId")["tag"].agg(", ".join)
        genome_text = movies["movieId"].map(descriptions).fillna("")
        tag_text = tag_text.str.cat(genome_text, sep=" ").str.strip()
    matrix = normalize(sparse.hstack(blocks, format="csr")).astype(np.float32)
    return matrix, tag_text
