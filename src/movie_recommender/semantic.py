"""Optional English WordNet reranking; no downloads during training/inference."""

import re
from functools import lru_cache

import numpy as np


def wordnet_scores(movie_tags: list[str], user_tags: str) -> np.ndarray:
    try:
        from nltk.corpus import wordnet

        wordnet.ensure_loaded()
    except (ImportError, LookupError) as exc:
        raise ValueError(
            'WordNet requires: pip install ".[wordnet]" then python -m nltk.downloader wordnet'
        ) from exc

    @lru_cache(maxsize=4096)
    def synsets(token):
        return wordnet.synsets(token)[:3]

    def tokens(text):
        # Deterministic limits keep this optional reranker bounded on large catalogs.
        return sorted(set(re.findall(r"[a-z]{3,}", text.lower())))[:24]

    user_synsets = [syn for token in tokens(user_tags) for syn in synsets(token)]

    def score(text):
        words = tokens(text)
        if not words or not user_synsets:
            return 0.0
        return float(
            np.mean(
                [
                    max(
                        (a.wup_similarity(b) or 0 for a in synsets(word) for b in user_synsets),
                        default=0.0,
                    )
                    for word in words
                ]
            )
        )

    return np.array([score(text) for text in movie_tags])
