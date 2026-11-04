"""CLI entry point; paths resolve relative to the current working directory."""

import argparse
import json
import sys
from pathlib import Path

from movie_recommender.data import load_dataset
from movie_recommender.evaluation import evaluate
from movie_recommender.model import MovieRecommender, RankingWeights


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(description="Train and run explainable movie recommendations")
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train from MovieLens-compatible CSV files")
    train.add_argument("--data-dir", type=Path, required=True)
    train.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    train.add_argument("--clusters", type=_positive, default=4)
    train.add_argument("--seed", type=int, default=42)
    rec = commands.add_parser("recommend", help="Recommend unseen movies for a user")
    rec.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    rec.add_argument("--user-id", type=_positive, required=True)
    rec.add_argument("--top-n", type=_positive, default=10)
    rec.add_argument("--output", type=Path, help="Write .csv or .json results")
    rec.add_argument("--wordnet", action="store_true", help="Enable optional English WordNet")
    rec.add_argument("--weights", type=float, nargs=4, metavar=("SIM", "CLUSTER", "QUALITY", "POP"))
    ev = commands.add_parser("evaluate", help="Retrain on a holdout split and compare a baseline")
    ev.add_argument("--data-dir", type=Path, required=True)
    ev.add_argument("--top-n", type=_positive, default=10)
    ev.add_argument("--clusters", type=_positive, default=4)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--max-users", type=_positive, default=1000)
    ev.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    info = commands.add_parser("info", help="Inspect a trusted trained model")
    info.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "train":
            data = load_dataset(args.data_dir)
            model = MovieRecommender(args.clusters, args.seed).fit(data)
            model.save(args.model)
            print(
                f"Trained {len(data.movies)} movies / {len(data.ratings)} ratings -> {args.model}"
            )
        elif args.command == "recommend":
            if args.output and args.output.suffix.lower() not in (".json", ".csv"):
                raise ValueError("Output must end in .csv or .json")
            weights = RankingWeights(*args.weights) if args.weights else RankingWeights()
            result = MovieRecommender.load(args.model).recommend(
                args.user_id, args.top_n, weights, args.wordnet
            )
            print(
                result[["movieId", "title", "score", "average_rating", "reason"]].to_string(
                    index=False
                )
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                if args.output.suffix.lower() == ".json":
                    result.to_json(args.output, orient="records", indent=2, force_ascii=False)
                else:
                    result.to_csv(args.output, index=False)
        elif args.command == "evaluate":
            report = evaluate(
                load_dataset(args.data_dir), args.top_n, args.clusters, args.seed, args.max_users
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(report, indent=2, ensure_ascii=False)
            args.output.write_text(content + "\n", encoding="utf-8")
            print(content)
        elif args.command == "info":
            model = MovieRecommender.load(args.model)
            print(
                json.dumps(
                    {
                        "movies": len(model.catalog_),
                        "ratings": len(model.ratings_),
                        "users": len(model.user_rows_),
                        "features": model.features_.shape[1],
                        "requested_clusters": model.n_clusters,
                        "cluster_sizes": model.catalog_["cluster"]
                        .value_counts()
                        .sort_index()
                        .to_dict(),
                        "seed": model.random_state,
                    },
                    indent=2,
                )
            )
    except (OSError, ValueError, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
