"""Validated MovieLens CSV loading, including the original notebook filenames."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["userId", "movieId", "tag"])
    )
    genome_scores: pd.DataFrame | None = None
    genome_tags: pd.DataFrame | None = None


def _read(directory: Path, names: tuple[str, ...], columns: list[str], required=False):
    for name in names:
        path = directory / name
        if path.is_file():
            try:
                strings = {key: "string" for key in ("title", "genres", "tag") if key in columns}
                return pd.read_csv(path, usecols=columns, dtype=strings)
            except (ValueError, pd.errors.ParserError) as exc:
                raise ValueError(f"Invalid {path.name}; required columns: {columns}") from exc
    if required:
        raise FileNotFoundError(f"Missing {names[0]} in {directory}")
    return None


def _ids(frame: pd.DataFrame, columns: list[str], label: str):
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if (
            values.isna().any()
            or not np.isfinite(values).all()
            or (values <= 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(f"{label}.{column} must contain positive integer IDs")
        frame[column] = values.astype("int64")


def load_dataset(directory: str | Path) -> Dataset:
    """Read only required columns; timestamps/links are not needed by the model.

    Duplicate user/movie ratings use the last CSV row, not the largest timestamp.
    Invalid rows fail early rather than silently changing the training population.
    """
    directory = Path(directory)
    movies = _read(directory, ("movies.csv", "movie.csv"), ["movieId", "title", "genres"], True)
    ratings = _read(directory, ("ratings.csv", "rating.csv"), ["userId", "movieId", "rating"], True)
    _ids(movies, ["movieId"], "movies")
    _ids(ratings, ["userId", "movieId"], "ratings")
    if movies.empty or movies["movieId"].duplicated().any():
        raise ValueError("movies must be nonempty with unique movieId values")
    if movies["title"].isna().any() or movies["title"].str.strip().eq("").any():
        raise ValueError("Movie titles cannot be empty")
    movies["genres"] = movies["genres"].fillna("(no genres listed)")
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    if ratings["rating"].isna().any() or not ratings["rating"].between(0.5, 5).all():
        raise ValueError("Ratings must be numeric values between 0.5 and 5")
    if not ratings["movieId"].isin(movies["movieId"]).all():
        raise ValueError("ratings references movie IDs absent from movies")
    ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last").reset_index(drop=True)
    if ratings.empty:
        raise ValueError("At least one rating is required")

    tags = _read(directory, ("tags.csv", "tag.csv"), ["userId", "movieId", "tag"])
    if tags is None:
        tags = pd.DataFrame(columns=["userId", "movieId", "tag"])
    else:
        _ids(tags, ["userId", "movieId"], "tags")
        tags = tags[tags["movieId"].isin(movies["movieId"])].dropna(subset=["tag"]).copy()
        tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
        tags = tags[tags["tag"].ne("")].drop_duplicates()

    scores = _read(
        directory,
        ("genome-scores.csv", "genome_scores.csv"),
        ["movieId", "tagId", "relevance"],
    )
    genome_tags = _read(directory, ("genome-tags.csv", "genome_tags.csv"), ["tagId", "tag"])
    if (scores is None) != (genome_tags is None):
        raise ValueError("Provide both genome-scores.csv and genome-tags.csv, or neither")
    if scores is not None:
        _ids(scores, ["movieId", "tagId"], "genome-scores")
        _ids(genome_tags, ["tagId"], "genome-tags")
        scores["relevance"] = pd.to_numeric(scores["relevance"], errors="coerce")
        if scores["relevance"].isna().any() or not scores["relevance"].between(0, 1).all():
            raise ValueError("Genome relevance must be between 0 and 1")
        if genome_tags["tagId"].duplicated().any() or genome_tags["tag"].isna().any():
            raise ValueError("Genome tag IDs must be unique and tag names must be present")
        if scores.duplicated(["movieId", "tagId"]).any():
            raise ValueError("Duplicate movieId/tagId in genome-scores")
        if not scores["tagId"].isin(genome_tags["tagId"]).all():
            raise ValueError("genome-scores references unknown tag IDs")
        scores = scores[scores["movieId"].isin(movies["movieId"])].copy()

    return Dataset(movies.reset_index(drop=True), ratings, tags, scores, genome_tags)
