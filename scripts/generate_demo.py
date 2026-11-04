"""Rebuild small, fully synthetic CSV fixtures without downloading any data."""

import csv
import random
from pathlib import Path

GROUPS = [
    ("Action|Adventure|Sci-Fi", ["space", "future", "exploration"], "Orbit"),
    ("Crime|Mystery|Thriller", ["detective", "suspense", "investigation"], "Clue"),
    ("Comedy|Romance|Drama", ["friendship", "romantic", "family"], "Summer"),
    ("Adventure|Animation|Children", ["animation", "magic", "children"], "Wonder"),
]
SUFFIXES = [
    "Journey",
    "Harbor",
    "Chronicles",
    "Garden",
    "Letters",
    "Bridge",
    "Moon",
    "Valley",
    "Road",
    "Island",
    "Dream",
    "Horizon",
]


def write_csv(directory, filename, columns, rows):
    with (directory / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    directory = Path(__file__).resolve().parents[1] / "data" / "sample"
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    movies = []
    for group, (genres, _, prefix) in enumerate(GROUPS):
        for i, suffix in enumerate(SUFFIXES):
            movies.append((group * 12 + i + 1, f"{prefix} {suffix} ({2000 + i})", genres))
    ratings, tags = [], []
    for i in range(24):
        user = 101 + i
        favorite = i % 4
        favorite_ids = rng.sample(range(favorite * 12 + 1, favorite * 12 + 13), 6)
        other_ids = rng.sample([m[0] for m in movies if (m[0] - 1) // 12 != favorite], 4)
        for movie in favorite_ids + other_ids:
            liked = movie in favorite_ids
            rating = rng.choice([4.0, 4.5, 5.0] if liked else [1.5, 2.0, 2.5, 3.0])
            ratings.append((user, movie, rating))
            if liked:
                for tag in GROUPS[favorite][1]:
                    tags.append((user, movie, tag))
    ratings.extend((9001, movie, 2.0) for movie in [1, 3, 13, 25])
    genome_tags = [
        (i * 3 + j + 1, tag) for i, (_, ts, _) in enumerate(GROUPS) for j, tag in enumerate(ts)
    ]
    scores = [
        (
            movie,
            tag_id,
            round(
                rng.uniform(0.75, 1.0)
                if (movie - 1) // 12 == (tag_id - 1) // 3
                else rng.uniform(0.0, 0.15),
                4,
            ),
        )
        for movie, _, _ in movies
        for tag_id, _ in genome_tags
    ]
    write_csv(directory, "movies.csv", ["movieId", "title", "genres"], movies)
    write_csv(directory, "ratings.csv", ["userId", "movieId", "rating"], ratings)
    write_csv(directory, "tags.csv", ["userId", "movieId", "tag"], tags)
    write_csv(directory, "genome-tags.csv", ["tagId", "tag"], genome_tags)
    write_csv(directory, "genome-scores.csv", ["movieId", "tagId", "relevance"], scores)
    print(f"Generated {len(movies)} synthetic movies / {len(ratings)} ratings in {directory}")


if __name__ == "__main__":
    main()
