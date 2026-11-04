# Movie Recommendation

An explainable movie recommender using **K-means, genres, and tags**, based on
research by **Nguyen Hai Lam**, with an [end-to-end notebook](notebooks/movie_recommendation.ipynb).
Includes a Python CLI, automated tests, and reproducible MovieLens results.

## Pipeline

```mermaid
flowchart TD
    A[Movie CSVs and ratings] --> B[Validate and deduplicate]
    B --> C[Encode genres, optional tags and genome]
    C --> D[Normalize features and fit K-means]
    D --> E[User profile and ranking scores]
    B --> E
    E --> F[Exclude previously rated movies]
    F --> G[Top-N recommendations]
    B --> H[Hold out one positive rating per eligible user]
    H --> I[Retrain with training-only feedback]
    I --> J[Compare with popularity baseline]
```

Ranking combines cosine similarity, cluster affinity, Bayesian rating quality,
and popularity. Users without history receive quality/popularity recommendations.
Scores are ranking signals, not predicted star ratings.

## Results

**MovieLens latest-small:** 9,742 movies, 100,836 ratings, 610 users.
Evaluation: 609 eligible users, one held-out rating >= 4 per user,
full unseen catalog, 4 clusters, seed 42. Held-out ratings and their tags are
removed before retraining; genome is excluded from evaluation.

| Method | Hit Rate@10 | NDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: |
| Content + K-means | 0.009852 | 0.006523 | 0.005587 |
| Popularity baseline | 0.105090 | 0.062846 | 0.049986 |

![Recommendation metrics and cluster sizes](results/movielens-small/results.png)

**The popularity baseline performs better in this experiment.** This development
snapshot is not a fixed research benchmark. Full metrics, example recommendations,
input hashes, and package versions are in [`results/movielens-small/`](results/movielens-small/).

## Quick start

Requires **Python 3.11+**. From the repository root, run in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,experiments]"
.\.venv\Scripts\movie-rec.exe train --data-dir data/sample
.\.venv\Scripts\movie-rec.exe recommend --user-id 101 --top-n 5
.\.venv\Scripts\movie-rec.exe evaluate --data-dir data/sample
```

`data/sample/` contains **synthetic fixtures**, separate from the real-data results.
On macOS/Linux, activate the environment with `source .venv/bin/activate`, then
use `python` and `movie-rec` directly.

## Reproduce the MovieLens experiment

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --download
.\.venv\Scripts\movie-rec.exe recommend --model artifacts/movielens-small.joblib --user-id 1 --top-n 10
```

The script downloads the official dataset, recreates the results, and saves the
trained model. Omit `--download` when the CSVs are already available locally.
Match the input hashes and dependency versions in `run.json` to reproduce the run.

## Notebook

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[notebooks]"
.\.venv\Scripts\python.exe -m jupyterlab notebooks/movie_recommendation.ipynb
```

Run all cells for data exploration, clustering, recommendations, and evaluation.
It uses local MovieLens CSVs when available, otherwise synthetic demo data.
Outputs are cleared in the committed notebook; generated charts and reports stay local.

## Data and usage

Provide `movies.csv` (`movieId,title,genres`) and `ratings.csv`
(`userId,movieId,rating`) through `--data-dir`. Genres are pipe-separated and ratings
range from 0.5 to 5. `tags.csv` is optional; `genome-scores.csv` and `genome-tags.csv`
must be supplied together. Legacy filenames from the notebook are also supported.

- `--clusters` and `--seed`: training configuration.
- `--weights`: similarity, cluster, quality, and popularity weights.
- `--output results.csv` or `results.json`: export recommendations.
- `movie-rec --help`: available commands and options.

Raw datasets, models, and the virtual environment are ignored by Git.
Only load joblib artifacts you trust.

## Structure

```text
src/movie_recommender/    # Data, features, model, evaluation, CLI
notebooks/               # End-to-end analysis using the Python package
scripts/                 # Demo generation and reproducible experiment
data/sample/             # Synthetic fixtures
results/movielens-small/ # Measured results and chart
tests/                   # Behavioral and CLI tests
.github/workflows/       # Windows/Linux CI
```

## Checks

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

MovieLens data: [GroupLens](https://grouplens.org/datasets/movielens/latest/).
Dataset terms and citation: [official README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
