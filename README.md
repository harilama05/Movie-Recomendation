# Movie Recommendation

An explainable movie recommendation system built from the [original research notebook](notebooks/movie_recommendation.ipynb)
by **Nguyen Hai Lam**. The project turns the notebook's genre/tag clustering approach
into a reusable Python package with training, recommendations, and offline evaluation.

**Included:** working code, synthetic test data, tests, GitHub Actions, and actual
MovieLens experiment results. Raw MovieLens files and trained models stay local.

## Pipeline

```mermaid
flowchart TD
    subgraph training[Offline training]
        A[MovieLens CSV files] --> B[Validate data and deduplicate ratings]
        B --> C[Genres + optional TF-IDF tags + optional genome]
        C --> D[L2-normalized sparse features]
        D --> E[K-means clustering]
        B --> F[Rating counts and Bayesian quality]
        D --> G[Saved model]
        E --> G
        F --> G
    end

    subgraph inference[Recommendation]
        U[User ID] --> H[Build profile from rating history]
        G --> H
        H --> I{History available?}
        I -->|Yes| J[Cosine similarity + cluster affinity + quality + popularity]
        I -->|No| K[Quality and popularity fallback]
        J --> L[Exclude every previously rated movie]
        K --> L
        L --> M[Top-N movies with ranking explanations]
    end

    subgraph evaluation[Offline evaluation]
        B --> N[Hold out one positive rating per eligible user]
        N --> O[Retrain using remaining ratings and training-only tags]
        O --> P[Rank the full unseen catalog]
        P --> Q[Compare with a training-only popularity baseline]
        Q --> R[Metrics, CSV results, and chart]
    end

    style G fill:#dbeafe,stroke:#2563eb
    style M fill:#ccfbf1,stroke:#0f766e
    style R fill:#fef3c7,stroke:#d97706
```

The evaluation branch trains a separate model after removing held-out feedback;
it does not reuse the full-data model. Genome is excluded from that branch.

## Results

The checked-in experiment uses a MovieLens `latest-small` development snapshot:
**9,742 movies, 100,836 ratings, 610 users**. We evaluated 609 eligible users,
holding out one rating of at least 4 stars per user; the remaining user had no
eligible positive rating. Configuration: **K=10, 4 clusters, seed=42**.

| Method | Hit Rate@10 / Recall@10 | Precision@10 | NDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Content + K-means | 0.009852 | 0.000985 | 0.006523 | 0.005587 |
| Popularity baseline | 0.105090 | 0.010509 | 0.062846 | 0.049986 |

![Recommendation metrics and movie cluster sizes](results/movielens-small/results.png)

**The popularity baseline performs better in this experiment.** Genre/tag similarity
and clustering alone do not capture user preference well enough here. These results
are reported as measured; the weights were not tuned on the held-out ratings.
The model's catalog coverage is 7.45% at K=10.

Artifacts in [`results/movielens-small/`](results/movielens-small/):

- `evaluation.json`: aggregate holdout metrics for both methods.
- `ranking_metrics.csv`: the comparison table in machine-readable form.
- `cluster_summary.csv`: full-data cluster sizes and dominant genres.
- `recommendations.json`: example movie IDs and ranking components for users 1, 2,
  and an unknown user. These examples use a separate model trained on all ratings.
- `run.json`: dataset CSV SHA-256 hashes, parameters, and dependency versions.
- `results.png`: the figure above.

`latest-small` is a development dataset that can change. This is a reproducible
development experiment for the recorded file hashes, rather than a fixed research
benchmark. See the [official dataset description](https://grouplens.org/datasets/movielens/latest/).

## Quick start

Requires **Python 3.11+**. Run commands from the repository root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,experiments]"
.\.venv\Scripts\movie-rec.exe train --data-dir data/sample
.\.venv\Scripts\movie-rec.exe recommend --user-id 101 --top-n 5
.\.venv\Scripts\movie-rec.exe evaluate --data-dir data/sample
```

Direct executable paths work without changing PowerShell execution policy.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,experiments]"
movie-rec train --data-dir data/sample
movie-rec recommend --user-id 101 --top-n 5
movie-rec evaluate --data-dir data/sample
```

The 48 movies and 244 ratings in `data/sample/` are **fully synthetic fixtures**,
created by `scripts/generate_demo.py`. They allow offline smoke tests; they are
separate from the real-data results above. User `101` likes Sci-Fi, user `9001`
has only low ratings, and `99999` demonstrates recommendations without history.

## Reproduce the MovieLens results

After installing the dependencies, run:

```powershell
.\.venv\Scripts\python.exe scripts/run_experiment.py --download
```

On macOS/Linux with the environment activated, use `python scripts/run_experiment.py --download`.
This downloads the official small dataset into `data/raw/`, retrains and evaluates
the model, recreates `results/movielens-small/`, and saves the full-data model at
`artifacts/movielens-small.joblib`. To rerun using downloaded CSVs without network
access, omit `--download`.

Use the generated model to print movie titles and export recommendations:

```powershell
.\.venv\Scripts\movie-rec.exe recommend --model artifacts/movielens-small.joblib --user-id 1 --top-n 10
.\.venv\Scripts\movie-rec.exe recommend --model artifacts/movielens-small.joblib --user-id 2 --output reports/user2.csv
```

The recorded package versions and input hashes are in `run.json`. Matching those
versions and hashes is required for close reproduction; numerical differences
across platforms are possible. The experiment fixes numerical libraries to one thread.

## CLI and Python API

The commands below assume the virtual environment is activated. On PowerShell,
you can continue using `.\.venv\Scripts\movie-rec.exe` instead of `movie-rec`.

```bash
movie-rec train --data-dir data/sample --clusters 4 --seed 42
movie-rec recommend --user-id 101 --top-n 10 --output reports/top10.json
movie-rec recommend --user-id 101 --weights 0.6 0.2 0.15 0.05
movie-rec evaluate --data-dir data/sample --top-n 10 --max-users 1000
movie-rec info
movie-rec --help
```

The default model path is `artifacts/model.joblib`. Training overwrites the chosen
artifact. Recommendation exports accept `.csv` or `.json`. `python -m movie_recommender`
is also supported. Scores are ranking signals in [0, 1], not predicted star ratings.

```python
from movie_recommender import MovieRecommender, load_dataset

data = load_dataset("data/sample")
model = MovieRecommender(n_clusters=4, random_state=42).fit(data)
print(model.recommend(user_id=101, top_n=5)[["title", "score", "reason"]])
model.save("artifacts/model.joblib")
```

Only load trusted joblib files. Artifacts contain training ratings and depend on
the Python/library versions used to create them.

## Method

1. Validate CSVs and deduplicate user/movie ratings, keeping the last CSV row.
2. Encode genres with multi-hot vectors, optional tags with TF-IDF (up to 5,000
   unigram/bigram features), and optional Tag Genome with relevance vectors.
3. Normalize each feature block, concatenate, normalize again, and fit K-means
   with `n_init=10` and a fixed seed. Titles and IDs are excluded from features.
4. Build a rating-weighted profile from movies rated at least 4 stars. If no movie
   qualifies, use all rated movies. Exclude **every previously rated movie**.
5. Rank unseen movies using:

```text
score = 0.55 × cosine similarity
      + 0.20 × cluster affinity
      + 0.20 × Bayesian rating quality
      + 0.05 × log popularity
```

Cluster affinity is the fraction of profile rating weight assigned to a cluster.
Bayesian quality is `(v*R + m*C) / (v+m) / 5`, where `v` is a movie's rating count,
`R` its mean rating, `C` the global mean, and `m` the median rating count among rated
movies, floored at 1. Popularity is `log1p(v) / max(log1p(max(v)), 1)`.
Custom weights are normalized by their sum. Unknown users receive
`0.8 × quality + 0.2 × popularity`. Ties use rating count, then movie ID.
Return up to N available unseen movies, with no duplicates.

Optional English WordNet reranking preserves the notebook's Wu-Palmer idea:

```bash
python -m pip install -e ".[wordnet]"
python -m nltk.downloader wordnet
movie-rec recommend --user-id 101 --wordnet
```

It averages cosine and WordNet similarity, using up to 24 unique tokens and 3 senses
per token. It does not preserve multiword phrase meaning and can be slow on large
catalogs. Training and default inference do not download anything.

### Evaluation protocol

Seeded leave-one-positive-out selects users with at least two ratings and at least
one rating >= 4. It removes one randomly chosen positive per selected user, then
**retrains** on the remaining ratings. Unselected users retain their full history.
Only tags associated with training user/movie pairs are retained. Genome is excluded
from evaluation because it was learned from feedback in the full dataset.
The full catalog and genre metadata are assumed known in advance.

Both methods rank the full unseen catalog; there is no negative sampling. With one
relevant item per user, Hit Rate equals Recall; Precision uses the requested K even
when fewer candidates remain. The popularity baseline counts only training ratings.
This is a random split, not a temporal evaluation or a test of new movie availability.

### Changes from the original notebook

- Look up actual user IDs instead of calculating row positions from IDs.
- Exclude numeric movie IDs from the entire rating history, including disliked movies.
- Compute rating statistics before tag aggregation to avoid duplicated rating counts.
- Use cluster affinity in a global ranking instead of rounding per-cluster quotas.
- Keep missing tags empty rather than inventing tags from cluster labels.
- Measure recommendation quality with held-out ratings and a baseline.

This remains a content/clustering model, without collaborative filtering or online
serving. Data and fitted features must fit in RAM. The original 20M dataset has not
been benchmarked here. Four clusters are inherited from the notebook, not an optimum
established for every dataset. Improving ranking should use a separate validation
split before evaluating on an untouched test set.

## Input data

| File | Required columns | Required? |
| --- | --- | --- |
| movies.csv | movieId, title, genres | Yes |
| ratings.csv | userId, movieId, rating | Yes |
| tags.csv | userId, movieId, tag | No |
| genome-scores.csv | movieId, tagId, relevance | Both genome files or neither |
| genome-tags.csv | tagId, tag | Both genome files or neither |

UTF-8 CSVs with headers; positive integer IDs; pipe-separated genres; ratings in
[0.5, 5]; relevance in [0, 1]. Movie IDs must be unique. Unknown movie IDs in ratings
are rejected; tags for unknown movies are ignored. Missing genres/tags are supported.
`links.csv` and timestamps are not used; duplicate ratings keep the last CSV row,
not necessarily the latest timestamp.

Legacy filenames from the notebook are also accepted: `movie.csv`, `rating.csv`,
`tag.csv`, `genome_scores.csv`, `genome_tags.csv`. Standard filenames take precedence.
To use [MovieLens 20M](https://grouplens.org/datasets/movielens/20m/), download it
separately and pass its CSV directory to `--data-dir`.

## Project structure

```text
movie-recommendation/
├── .github/workflows/ci.yml       # Automated checks
├── data/sample/                   # Synthetic test fixtures
├── notebooks/
│   └── movie_recommendation.ipynb # Original research notebook
├── results/movielens-small/       # Measured metrics, recommendations, chart
├── scripts/
│   ├── generate_demo.py          # Rebuild synthetic fixtures
│   └── run_experiment.py         # Reproduce MovieLens results
├── src/movie_recommender/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                    # Command-line interface
│   ├── data.py                   # CSV loading and validation
│   ├── evaluation.py             # Holdout evaluation and baseline
│   ├── features.py               # Sparse feature encoding
│   ├── model.py                  # Training, ranking, persistence
│   └── semantic.py               # Optional WordNet scoring
├── tests/test_recommender.py
├── .gitignore
├── pyproject.toml
└── README.md
```

Local runtime directories are ignored by Git and created only when needed:
`.venv/` for the Python environment, `data/raw/` for downloaded datasets,
`artifacts/` for trained models, and `reports/` for ad-hoc exports.
They are not empty placeholder folders in the repository.

The original notebook is an archive of the initial research, including old APIs
and outputs. Use the package/CLI for the current implementation.

## Verification

```bash
python -m pip install -e ".[dev,experiments]"
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m build
```

CI also trains, recommends, and evaluates on synthetic fixtures. The archived
notebook is excluded from linting. The real-data experiment is run explicitly,
rather than downloading MovieLens on every CI build.

## Push to GitHub

This folder already contains Git history. Create an empty GitHub repository, then:

```bash
git status
git add .
git diff --cached --stat
git commit -m "Complete movie recommendation package and experiment results"
git branch -M main
git remote -v
```

Set the remote to your repository (choose the appropriate command):

```bash
# If origin does not exist:
git remote add origin https://github.com/YOUR_USERNAME/movie-recommendation.git
# If origin already exists and you want to change it:
git remote set-url origin https://github.com/YOUR_USERNAME/movie-recommendation.git
git push -u origin main
```

## Acknowledgments

Original notebook: Nguyen Hai Lam, November 2024.
MovieLens: F. Maxwell Harper and Joseph A. Konstan. 2015.
*The MovieLens Datasets: History and Context.* ACM TiiS 5(4), Article 19.
[DOI](https://doi.org/10.1145/2827872).
MovieLens retains its [dataset terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
Raw source files are downloaded locally and are not committed to this repository.
