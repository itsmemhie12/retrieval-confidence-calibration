"""BM25 search and candidate features."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Function, tokenize

FEATURES = [
    "body_bm25", "name_bm25", "trigram_similarity", "body_vs_top", "name_vs_top", "trigram_vs_top",
    "body_reciprocal_rank", "trigram_reciprocal_rank", "query_words_in_name", "query_words_in_body",
    "name_words_in_query", "log_code_length", "is_private",
]
POOL = 10


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.size = len(documents)
        lengths = np.array([len(d) for d in documents], dtype=float)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, words in enumerate(documents):
            for word, count in Counter(words).items():
                postings[word].append((index, count))
        self.weights = {}
        for word, entries in postings.items():
            ids = np.array([e[0] for e in entries])
            tf = np.array([e[1] for e in entries], dtype=float)
            idf = np.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            self.weights[word] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def score(self, query: list[str]) -> np.ndarray:
        total = np.zeros(self.size)
        for word in set(query):
            if word in self.weights:
                ids, values = self.weights[word]
                total[ids] += values
        return total


def _ranks(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores))
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return ranks


def build_candidates(functions: list[Function]) -> dict[str, np.ndarray]:
    """Search one split with its own functions only, and describe up to POOL candidates per query."""
    names = [tokenize(f.name) for f in functions]
    codes = [tokenize(f.code) for f in functions]
    body, name = BM25(codes), BM25(names)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True)
    matrix = vectorizer.fit_transform([" ".join(n * 3 + c) for n, c in zip(names, codes)])

    rows, labels, queries, groups, candidates = [], [], [], [], []
    for index, item in enumerate(functions):
        words = tokenize(item.query)
        unique = set(words)
        b, n = body.score(words), name.score(words)
        t = (matrix @ vectorizer.transform([" ".join(words)]).T).toarray().ravel()
        rb, rn, rt = _ranks(b), _ranks(n), _ranks(t)
        # Each channel contributes in turn until the pool is full.
        pool = np.argsort(np.minimum(np.minimum(rb, rn), rt), kind="stable")[:POOL]
        for c in pool:
            in_name, in_code = unique & set(names[c]), unique & set(codes[c])
            rows.append([
                b[c], n[c], t[c],
                b[c] / max(b.max(), 1e-9), n[c] / max(n.max(), 1e-9), t[c] / max(t.max(), 1e-9),
                1 / rb[c], 1 / rt[c],
                len(in_name) / len(unique), len(in_code) / len(unique), len(in_name) / max(len(set(names[c])), 1),
                np.log1p(len(codes[c])), float(functions[c].name.startswith("_")),
            ])
            labels.append(c == index)
            queries.append(index)
            groups.append(item.group)
            candidates.append(c)
    x = np.array(rows)
    column = {name: x[:, i] for i, name in enumerate(FEATURES)}
    baselines = {
        "bm25": column["body_bm25"],
        "trigram": column["trigram_similarity"],
        "untrained_sum": column["body_vs_top"] + column["trigram_vs_top"],
    }
    return {
        "x": x, "y": np.array(labels, dtype=int), "query": np.array(queries),
        "group": np.array(groups), "candidate": np.array(candidates), "baselines": baselines, "n_queries": len(functions),
    }
