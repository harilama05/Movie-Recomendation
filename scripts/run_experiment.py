"""Reproduce the checked-in MovieLens development-snapshot experiment.

Downloads only with --download. Raw data and trained artifacts are kept out of Git.
The results directory contains aggregate metrics, a plot, and derived ranking scores.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from movie_recommender import MovieRecommender, load_dataset
from movie_recommender.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_dataset(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory.parent / "ml-latest-small.zip"
    if not archive_path.is_file():
        print(f"Downloading {DATA_URL}", flush=True)
        temporary = archive_path.with_suffix(".download")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            with temporary.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        temporary.replace(archive_path)
    # Extract a fixed allowlist to explicit paths, never archive-provided paths.
    with zipfile.ZipFile(archive_path) as archive:
        for filename in ("movies.csv", "ratings.csv", "tags.csv", "README.txt"):
            content = archive.read(f"ml-latest-small/{filename}")
            (directory / filename).write_bytes(content)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def plot_results(report, cluster_summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.patch.set_facecolor("#f8fafc")
    names = ["hit_rate", "ndcg", "mrr"]
    positions = np.arange(len(names))
    colors = ["#2563eb", "#64748b"]
    for offset, (key, label) in enumerate(
        [("model", "Content + K-means"), ("popularity_baseline", "Popularity baseline")]
    ):
        values = [report[key][name] for name in names]
        bars = axes[0].bar(
            positions + (offset - 0.5) * 0.34, values, 0.34, color=colors[offset], label=label
        )
        axes[0].bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    axes[0].set_xticks(
        positions, [f"Hit Rate@{report['k']}", f"NDCG@{report['k']}", f"MRR@{report['k']}"]
    )
    axes[0].set_ylim(
        0,
        max(report[key][name] for key in ("model", "popularity_baseline") for name in names) * 1.35
        + 0.01,
    )
    axes[0].set_ylabel("Score (higher is better)")
    axes[0].set_title("Held-out recommendation quality", loc="left", fontweight="bold", pad=16)
    axes[0].legend(frameon=False, loc="upper right")
    labels = [f"Cluster {row.cluster}\n{row.top_genres}" for row in cluster_summary.itertuples()]
    bars = axes[1].barh(labels, cluster_summary["movies"], color="#14b8a6", height=0.6)
    axes[1].bar_label(bars, padding=5, fontsize=9)
    axes[1].set_xlim(0, cluster_summary["movies"].max() * 1.24)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Movies")
    axes[1].set_title("Full-data model: catalog clusters", loc="left", fontweight="bold", pad=16)
    for axis in axes:
        axis.set_facecolor("#f8fafc")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y" if axis is axes[0] else "x", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle(
        "MovieLens latest-small · Reproducible development experiment",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.025,
        f"Seed {report['seed']} · {report['evaluated_users']} users · one held-out positive/user · "
        "full unseen catalog · genome excluded",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.92), w_pad=3)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Download the official small dataset"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/ml-latest-small")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/movielens-small")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.download:
        download_dataset(args.data_dir)
    data = load_dataset(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(data.movies):,} movies / {len(data.ratings):,} ratings", flush=True)
    # One BLAS/OpenMP thread improves reproducibility and avoids oversubscription.
    with threadpool_limits(limits=1):
        report = evaluate(data, args.top_n, args.clusters, args.seed, args.max_users)
        model = MovieRecommender(args.clusters, args.seed).fit(data)
    write_json(args.output_dir / "evaluation.json", report)
    metric_rows = [{"method": name, **report[name]} for name in ("model", "popularity_baseline")]
    pd.DataFrame(metric_rows).to_csv(args.output_dir / "ranking_metrics.csv", index=False)
    clusters = []
    for cluster, frame in model.catalog_.groupby("cluster"):
        genre_counts = frame["genres"].str.split("|").explode().value_counts()
        genre_counts = genre_counts.drop("(no genres listed)", errors="ignore")
        clusters.append(
            {
                "cluster": int(cluster),
                "movies": len(frame),
                "top_genres": ", ".join(genre_counts.head(2).index),
            }
        )
    cluster_summary = pd.DataFrame(clusters)
    cluster_summary.to_csv(args.output_dir / "cluster_summary.csv", index=False)
    # Commit derived scores/IDs only; titles and source ratings stay in local raw data.
    examples = {}
    for user in (1, 2, 99999):
        ranking = model.recommend(user, args.top_n)
        examples[str(user)] = json.loads(
            ranking[
                [
                    "movieId",
                    "score",
                    "similarity",
                    "cluster_affinity",
                    "quality",
                    "popularity",
                    "reason",
                ]
            ].to_json(orient="records")
        )
    write_json(args.output_dir / "recommendations.json", examples)
    source_hashes = {}
    for path in sorted(args.data_dir.glob("*.csv")):
        with path.open("rb") as source:
            source_hashes[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = {
        "dataset": args.data_dir.name,
        "source_url": DATA_URL if args.data_dir.name == "ml-latest-small" else None,
        "dataset_sha256": source_hashes,
        "movies": len(data.movies),
        "ratings": len(data.ratings),
        "users": int(data.ratings["userId"].nunique()),
        "seed": args.seed,
        "clusters": args.clusters,
        "k": args.top_n,
        "ranking_weights": {
            "similarity": 0.55,
            "cluster": 0.20,
            "quality": 0.20,
            "popularity": 0.05,
        },
        "example_model": "trained on all ratings; examples are separate from holdout evaluation",
        "python": platform.python_version(),
        "platform": platform.system(),
        "threads": 1,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib")
        },
        "note": (
            "Development snapshot, not a fixed research benchmark. Match CSV hashes to reproduce."
        ),
    }
    write_json(args.output_dir / "run.json", metadata)
    plot_results(report, cluster_summary, args.output_dir / "results.png")
    model.save(ROOT / "artifacts/movielens-small.joblib")
    print(json.dumps(report, indent=2))
    print(f"Results saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Experiment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
