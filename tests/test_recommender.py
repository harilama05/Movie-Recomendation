import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from movie_recommender import Dataset, MovieRecommender, RankingWeights, load_dataset
from movie_recommender.cli import main
from movie_recommender.evaluation import evaluate

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = threadpool_limits(limits=1)
        cls.data = load_dataset(SAMPLE)
        cls.model = MovieRecommender().fit(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def test_excludes_all_seen_movies_including_disliked(self):
        for user in (101, 9001):
            result = self.model.recommend(user, 100)
            seen = self.data.ratings.query("userId == @user")["movieId"]
            self.assertFalse(result["movieId"].isin(seen).any())
            self.assertEqual(len(result), len(self.data.movies) - seen.nunique())
            self.assertTrue(result["movieId"].is_unique)

    def test_arbitrary_user_id_and_preferences(self):
        result = self.model.recommend(101, 5)
        self.assertEqual(len(result), 5)
        self.assertTrue(result["genres"].str.contains("Sci-Fi", regex=False).all())
        self.assertTrue(result["score"].between(0, 1).all())
        self.assertTrue(result["score"].is_monotonic_decreasing)

    def test_cold_start_and_no_likes(self):
        self.assertEqual(self.model.recommend(99999, 3).iloc[0]["reason"], "popular-fallback")
        self.assertEqual(self.model.recommend(9001, 3).iloc[0]["reason"], "rated-history")

    def test_every_movie_seen_returns_typed_empty_result(self):
        ratings = pd.DataFrame(
            {
                "userId": 7,
                "movieId": self.data.movies["movieId"],
                "rating": 3.0,
            }
        )
        model = MovieRecommender().fit(Dataset(self.data.movies.copy(), ratings))
        result = model.recommend(7)
        self.assertTrue(result.empty)
        self.assertIn("score", result.columns)

    def test_optional_metadata_and_missing_genres(self):
        movies = self.data.movies.copy()
        movies["genres"] = "(no genres listed)"
        model = MovieRecommender(1).fit(Dataset(movies, self.data.ratings.copy()))
        self.assertEqual(len(model.recommend(101, 3)), 3)

    def test_tag_multiplicity_does_not_duplicate_ratings(self):
        counts = self.data.ratings.groupby("movieId").size()
        actual = self.model.catalog_.set_index("movieId")["rating_count"]
        self.assertEqual(int(actual.sum()), len(self.data.ratings))
        pd.testing.assert_series_equal(
            actual, counts.reindex(actual.index, fill_value=0), check_names=False
        )

    def test_deterministic_and_serializable(self):
        other = MovieRecommender().fit(self.data)
        pd.testing.assert_frame_equal(self.model.recommend(101), other.recommend(101))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            self.model.save(path)
            restored = MovieRecommender.load(path)
            pd.testing.assert_frame_equal(self.model.recommend(101), restored.recommend(101))

    def test_custom_weights(self):
        result = self.model.recommend(101, weights=RankingWeights(0, 0, 1, 0))
        np.testing.assert_allclose(result["score"], result["quality"])

    def test_invalid_parameters(self):
        for weights in ((-1, 1, 1, 1), (0, 0, 0, 0), (float("nan"), 1, 1, 1)):
            with self.assertRaises(ValueError):
                RankingWeights(*weights)
        with self.assertRaises(ValueError):
            self.model.recommend(101, 0)
        with self.assertRaises(ValueError):
            MovieRecommender(1000).fit(self.data)
        with self.assertRaises(ValueError):
            MovieRecommender().recommend(101)

    def test_evaluation_is_reproducible_and_bounded(self):
        report = evaluate(self.data, top_n=5, max_users=8)
        self.assertEqual(report, evaluate(self.data, top_n=5, max_users=8))
        self.assertEqual(report["evaluated_users"], 8)
        self.assertEqual(report["train_ratings"], len(self.data.ratings) - 8)
        for name in ("model", "popularity_baseline"):
            for value in report[name].values():
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 1)

    def test_evaluation_removes_held_feedback_before_fit(self):
        captured = []
        original = MovieRecommender.fit

        def record(model, training):
            captured.append(training)
            return original(model, training)

        with patch.object(MovieRecommender, "fit", record):
            evaluate(self.data, max_users=4)
        train = captured[0]
        self.assertIsNone(train.genome_scores)
        pairs = set(zip(train.ratings.userId, train.ratings.movieId, strict=True))
        self.assertTrue(all((t.userId, t.movieId) in pairs for t in train.tags.itertuples()))
        self.assertEqual(len(self.data.ratings) - len(train.ratings), 4)

    def test_cli_train_recommend_evaluate_info_and_error(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            model = str(Path(directory) / "model.joblib")
            output = Path(directory) / "results.json"
            report = Path(directory) / "eval.json"
            self.assertEqual(main(["train", "--data-dir", str(SAMPLE), "--model", model]), 0)
            self.assertEqual(
                main(
                    [
                        "recommend",
                        "--model",
                        model,
                        "--user-id",
                        "101",
                        "--output",
                        str(output),
                    ]
                ),
                0,
            )
            self.assertEqual(len(json.loads(output.read_text(encoding="utf-8"))), 10)
            self.assertEqual(main(["info", "--model", model]), 0)
            self.assertEqual(
                main(
                    [
                        "evaluate",
                        "--data-dir",
                        str(SAMPLE),
                        "--max-users",
                        "3",
                        "--output",
                        str(report),
                    ]
                ),
                0,
            )
            self.assertEqual(json.loads(report.read_text())["evaluated_users"], 3)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["train", "--data-dir", str(Path(directory) / "missing")]), 1)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.movies = pd.DataFrame(
            {"movieId": [1, 2], "title": ["A", "B"], "genres": ["Drama", None]}
        )
        self.ratings = pd.DataFrame({"userId": [42, 42], "movieId": [1, 2], "rating": [5, 2]})
        self.write()

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        self.movies.to_csv(self.directory / "movies.csv", index=False)
        self.ratings.to_csv(self.directory / "ratings.csv", index=False)

    def test_minimal_and_original_filenames(self):
        (self.directory / "movies.csv").rename(self.directory / "movie.csv")
        (self.directory / "ratings.csv").rename(self.directory / "rating.csv")
        data = load_dataset(self.directory)
        self.assertTrue(data.tags.empty)
        self.assertIsNone(data.genome_scores)
        self.assertEqual(data.movies.iloc[1]["genres"], "(no genres listed)")

    def test_duplicate_rating_last_row_wins(self):
        self.ratings = pd.concat(
            [self.ratings, pd.DataFrame({"userId": [42], "movieId": [1], "rating": [3]})]
        )
        self.write()
        data = load_dataset(self.directory)
        self.assertEqual(len(data.ratings), 2)
        self.assertEqual(data.ratings.query("movieId == 1").iloc[0]["rating"], 3)

    def test_invalid_ratings(self):
        for rating in [float("nan"), 0, 6, "bad"]:
            with self.subTest(rating=rating):
                self.ratings["rating"] = [rating, 2]
                self.write()
                with self.assertRaises(ValueError):
                    load_dataset(self.directory)

    def test_unknown_movie_and_duplicate_movies(self):
        self.ratings.loc[0, "movieId"] = 999
        self.write()
        with self.assertRaisesRegex(ValueError, "absent"):
            load_dataset(self.directory)
        self.ratings.loc[0, "movieId"] = 1
        self.movies["movieId"] = 1
        self.write()
        with self.assertRaisesRegex(ValueError, "unique"):
            load_dataset(self.directory)

    def test_incomplete_genome_pair(self):
        pd.DataFrame({"tagId": [1], "tag": ["drama"]}).to_csv(
            self.directory / "genome-tags.csv", index=False
        )
        with self.assertRaisesRegex(ValueError, "both"):
            load_dataset(self.directory)

    def test_invalid_ids(self):
        self.ratings["userId"] = [0.5, 42]
        self.write()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            load_dataset(self.directory)


if __name__ == "__main__":
    unittest.main()
