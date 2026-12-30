import json
from pathlib import Path

import numpy as np
import pytest

from retrieval_calibration import study
from retrieval_calibration.corpus import Function, first_sentence, load_standard_library, mask_name, split_of, tokenize
from retrieval_calibration.search import BM25, POOL, build_candidates


@pytest.fixture(scope="module")
def functions():
    return load_standard_library()


def fake_split(seed, queries=300, groups=12):
    """One informative feature among noise, so a sound pipeline must beat chance."""
    rng = np.random.default_rng(seed)
    query = np.repeat(np.arange(queries), 5)
    y = np.zeros(queries * 5, dtype=int)
    y[np.arange(queries) * 5 + rng.integers(0, 5, queries)] = 1
    x = np.column_stack([y * 1.5 + rng.normal(size=len(y)), rng.normal(size=(len(y), 20))])
    return {"x": x, "y": y, "query": query, "group": np.array([f"g{q % groups}" for q in query]), "candidate": query, "baselines": {"bm25": rng.normal(size=len(y))}, "n_queries": queries}


def test_tokenize_splits_identifiers():
    assert tokenize("parseHTTPHeader get_items2") == ["parse", "httpheader", "get", "items"]


def test_first_sentence_and_name_mask():
    assert first_sentence("Open a file. Then read it.\n\nMore.") == "Open a file."
    assert mask_name("Call open to open_file quickly", "open") == "Call to open_file quickly"


def test_docstrings_never_reach_the_index(functions):
    leaked = [f.qualname for f in functions if f.query in " ".join(f.code.split())]
    # A comment may repeat the wording by chance, but the docstring itself must be gone.
    assert len(leaked) / len(functions) < 0.005


def test_queries_are_unique(functions):
    queries = [f.query.lower() for f in functions]
    assert len(queries) == len(set(queries))


def test_modules_never_cross_splits(functions):
    seen = {}
    for f in functions:
        assert seen.setdefault(f.group, split_of(f.group)) == split_of(f.group)
    assert set(seen.values()) == {"train", "validation", "test"}


def test_bm25_prefers_rare_matching_words():
    scores = BM25([["read", "file"], ["read", "socket"], ["read", "read", "read"]]).score(["read", "socket"])
    assert scores.argmax() == 1


def test_candidate_pool_is_limited_and_labels_are_exact():
    items = [Function("m", f"m.f{i}", f"load_{w}", f"def load_{w}(): return {w}_reader", f"Load the {w} from disk") for i, w in enumerate(["apple", "banana", "cherry"] * 5)]
    data = build_candidates(items)
    assert np.bincount(data["query"]).max() <= POOL
    assert (np.bincount(data["query"], data["y"]) <= 1).all()


def test_calibration_error_on_known_values():
    assert study.expected_calibration_error(np.array([0.95, 0.95]), np.array([1, 0])) == pytest.approx(0.45)
    assert study.expected_calibration_error(np.full(10, 0.5), np.array([0, 1] * 5)) == pytest.approx(0)


def test_missing_target_counts_as_wrong():
    data = {"query": np.array([0, 0, 1]), "y": np.array([0, 1, 0]), "n_queries": 3}
    assert study.first_correct(np.array([0.1, 0.9, 0.5]), data).tolist() == [1, 0, 0]


def test_threshold_reports_silence():
    data = {"query": np.array([0, 1]), "y": np.array([1, 0]), "n_queries": 2}
    result = study.at_threshold(np.array([0.9, 0.2]), data, 0.95)
    assert result["suggestions"] == 0 and result["precision"] is None


def test_shuffled_labels_remove_the_learned_signal():
    parts = [fake_split(s) for s in (1, 2, 3)]
    real, control = study.run(*parts), study.run(*parts, shuffle_labels=True)
    assert real["test"]["auc"] > 0.8
    assert control["test"]["auc"] < real["test"]["auc"] - 0.1


def test_calibration_is_scored_on_modules_it_never_saw():
    data = fake_split(5)
    p = 1 / (1 + np.exp(-data["x"][:, 0]))
    before = study.cross_fitted("isotonic", p, data["y"], data["group"])
    mine, changed = data["group"] == "g0", data["y"].copy()
    changed[mine] = 1 - changed[mine]
    # Changing one module's labels must not change that module's own confidences.
    assert np.array_equal(before[mine], study.cross_fitted("isotonic", p, changed, data["group"])[mine])


def test_choices_do_not_depend_on_test_data():
    train, validation = fake_split(1), fake_split(2)
    first = study.run(train, validation, fake_split(3))["chosen_on_validation"]
    second = study.run(train, validation, fake_split(4))["chosen_on_validation"]
    assert first == second


def test_published_results_match_the_readme():
    root = Path(__file__).parents[1]
    result, readme = json.loads((root / "results/results.json").read_text()), (root / "README.md").read_text(encoding="utf-8")
    for value in (*(b["top1"] for b in result["test"]["baselines"].values()), result["test"]["top1_model"], result["test"]["auc"], result["test"]["ece_top_suggestions"], result["negative_control_shuffled_labels"]["top1_mean"]):
        assert f"{value:.3f}" in readme
    errors = result["test"]["errors"]
    assert f"wrong for {errors['wrong']} of 942" in readme and errors["wrong"] == errors["not_in_pool"] + errors["outranked"]
    assert f"| {errors['not_in_pool']} |" in readme and f"In {errors['outranked_by_same_module']} of those {errors['outranked']}" in readme
