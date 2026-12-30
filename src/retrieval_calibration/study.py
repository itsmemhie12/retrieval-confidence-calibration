"""Train, calibrate and choose settings on validation data, then score the test modules."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PENALTIES = [0.01, 0.1, 1.0, 10.0]
THRESHOLDS = np.round(np.arange(0.30, 0.96, 0.05), 2)
TARGET_PRECISION = 0.80


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Sigmoid:
    def fit(self, p, y):
        self.model = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.model.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return self.model.predict(p)


class Identity:
    def fit(self, p, y):
        return self

    def predict(self, p):
        return p


CALIBRATORS = {"none": Identity, "sigmoid": Sigmoid, "isotonic": Isotonic}


def fit_ranker(x, y, c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(x, y)


def cross_fitted(name, p, y, groups, folds=5):
    """Calibrated confidences, each from a calibrator that never saw that module."""
    unique = np.unique(groups)
    fold = {g: i % folds for i, g in enumerate(unique)}
    ids = np.array([fold[g] for g in groups])
    out = np.empty(len(p))
    for f in range(folds):
        out[ids == f] = CALIBRATORS[name]().fit(p[ids != f], y[ids != f]).predict(p[ids == f])
    return out


def expected_calibration_error(p, y, bins=10):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any()))


def reliability(p, y, bins=10):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return [
        {"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int((which == b).sum()),
         "predicted": float(p[which == b].mean()), "observed": float(y[which == b].mean())}
        for b in range(bins) if (which == b).any()
    ]


def first_correct(scores, data):
    """1 for each query whose top candidate is right. A target missing from the pool counts as wrong."""
    hit = np.zeros(data["n_queries"])
    order = np.lexsort((-scores, data["query"]))
    _, start = np.unique(data["query"][order], return_index=True)
    top = order[start]
    hit[data["query"][top]] = data["y"][top]
    return hit


def top_candidates(p, data):
    order = np.lexsort((-p, data["query"]))
    _, start = np.unique(data["query"][order], return_index=True)
    return order[start]


def at_threshold(p, data, threshold):
    """Suggest the top candidate only when its confidence reaches the threshold."""
    top = top_candidates(p, data)
    shown = top[p[top] >= threshold]
    return {
        "threshold": float(threshold), "suggestions": int(len(shown)),
        "precision": float(data["y"][shown].mean()) if len(shown) else None,
        "coverage": float(len(shown) / data["n_queries"]),
    }


def choose_threshold(p, data):
    """Lowest threshold that reaches the target precision on validation data."""
    for threshold in THRESHOLDS:
        result = at_threshold(p, data, threshold)
        if result["suggestions"] >= 30 and result["precision"] >= TARGET_PRECISION:
            return float(threshold)
    return None


def cluster_bootstrap(values, groups, repeats=2000, seed=7):
    """95% interval that resamples whole modules, because functions in one module are related."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inverse, values), np.bincount(inverse)
    picks = rng.integers(0, len(unique), (repeats, len(unique)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def threshold_interval(p, data, threshold, repeats=2000, seed=7):
    top = top_candidates(p, data)
    shown = top[p[top] >= threshold]
    if not len(shown):
        return None
    return cluster_bootstrap(data["y"][shown], data["group"][shown], repeats, seed)


def run(train, validation, test, shuffle_labels=False, seed=7):
    y = train["y"]
    if shuffle_labels:  # Negative control: the same data with meaningless labels.
        y = np.random.default_rng(seed).permutation(y)
    losses = {}
    for c in PENALTIES:
        losses[c] = log_loss(validation["y"], fit_ranker(train["x"], y, c).predict_proba(validation["x"])[:, 1])
    c = min(losses, key=losses.get)
    model = fit_ranker(train["x"], y, c)
    raw_validation = model.predict_proba(validation["x"])[:, 1]
    held_out = {name: cross_fitted(name, raw_validation, validation["y"], validation["group"]) for name in CALIBRATORS}
    briers = {name: brier_score_loss(validation["y"], p) for name, p in held_out.items()}
    method = min(briers, key=briers.get)
    calibrator = CALIBRATORS[method]().fit(raw_validation, validation["y"])
    threshold = choose_threshold(held_out[method], validation)

    # Everything above is fixed before the next line reads the test modules.
    raw = model.predict_proba(test["x"])[:, 1]
    p = calibrator.predict(raw)
    query_group = np.empty(test["n_queries"], dtype=object)
    query_group[test["query"]] = test["group"]
    modules = query_group.astype(str)
    ours = first_correct(raw, test)
    baselines = {}
    for name, scores in test["baselines"].items():
        base = first_correct(scores, test)
        baselines[name] = {"top1": float(base.mean()), "interval": cluster_bootstrap(base, modules),
                           "model_gain": float((ours - base).mean()), "model_gain_interval": cluster_bootstrap(ours - base, modules)}
    top, raw_top = top_candidates(p, test), top_candidates(raw, test)
    report = {
        "chosen_on_validation": {"C": c, "calibrator": method, "threshold": threshold, "target_precision": TARGET_PRECISION,
                                 "cross_fitted_brier": briers,
                                 "sweep": [at_threshold(held_out[method], validation, t) for t in THRESHOLDS]},
        "test": {
            "queries": int(test["n_queries"]), "modules": int(len(np.unique(test["group"]))),
            "target_in_pool": float(test["y"].sum() / test["n_queries"]),
            "top1_model": float(ours.mean()), "top1_model_interval": cluster_bootstrap(ours, modules),
            "baselines": baselines,
            "auc": float(roc_auc_score(test["y"], raw)), "brier": float(brier_score_loss(test["y"], p)),
            "ece_all_candidates": expected_calibration_error(p, test["y"]),
            "ece_top_suggestions": expected_calibration_error(p[top], test["y"][top]),
            "top_suggestion_mean_confidence": float(p[top].mean()), "reliability": reliability(p, test["y"]),
            "sweep_exploratory": [{**at_threshold(p, test, t), "interval": threshold_interval(p, test, t)} for t in THRESHOLDS],
        },
        "first_results": raw_top.tolist(),
        "coefficients": model[-1].coef_[0].tolist(),
    }
    if threshold is not None:
        chosen = at_threshold(p, test, threshold)
        if chosen["suggestions"]:
            chosen["precision_interval"] = threshold_interval(p, test, threshold)
        report["test"]["preselected_threshold"] = chosen
    return report


def error_analysis(data, first, functions):
    """Why the first result was wrong. `first` holds the position of each query's top candidate."""
    in_pool = np.bincount(data["query"], data["y"], minlength=data["n_queries"]) > 0
    wrong = [i for i in first if not data["y"][i]]
    outranked = [(functions[data["query"][i]], functions[data["candidate"][i]]) for i in wrong if in_pool[data["query"][i]]]
    return {"wrong": len(wrong), "not_in_pool": int((~in_pool).sum()), "outranked": len(outranked),
            "outranked_by_same_module": sum(a.group == b.group for a, b in outranked),
            "outranked_by_same_name": sum(a.name == b.name for a, b in outranked)}


def shuffled_control(train, validation, test, repeats=50):
    """Negative control. One permutation is a noisy draw, so report the spread of many."""
    scores = [run(train, validation, test, shuffle_labels=True, seed=seed)["test"] for seed in range(repeats)]
    top1 = [s["top1_model"] for s in scores]
    return {"repeats": repeats, "top1_mean": float(np.mean(top1)), "top1_min": float(min(top1)), "top1_max": float(max(top1)),
            "auc_mean": float(np.mean([s["auc"] for s in scores]))}
