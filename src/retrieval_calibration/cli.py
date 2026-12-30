from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import load_standard_library, name_words_remaining, python_version, split_of
from .search import FEATURES, build_candidates
from .study import error_analysis, run, shuffled_control


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the calibration study on the Python standard library.")
    parser.add_argument("--stdlib", type=Path, help="Folder with another Python version's standard library")
    parser.add_argument("--output", type=Path, default=Path("results/latest.json"))
    args = parser.parse_args()

    functions = load_standard_library(args.stdlib)
    splits = {name: [f for f in functions if split_of(f.group) == name] for name in ("train", "validation", "test")}
    data = {name: build_candidates(items) for name, items in splits.items()}
    report = run(data["train"], data["validation"], data["test"])
    report["test"]["errors"] = error_analysis(data["test"], report.pop("first_results"), splits["test"])
    report["coefficients"] = dict(zip(FEATURES, report["coefficients"]))
    report["negative_control_shuffled_labels"] = control = shuffled_control(data["train"], data["validation"], data["test"])
    report["data"] = {
        "python": python_version() if args.stdlib is None else args.stdlib.name,
        "queries_with_every_name_word": name_words_remaining(functions),
        "splits": {n: {"modules": len({f.group for f in s}), "queries": len(s), "candidate_rows": len(data[n]["y"])} for n, s in splits.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    t = report["test"]
    print(f"Python {report['data']['python']}: {t['queries']} test queries from {t['modules']} unseen modules")
    print(f"First result correct   " + "   ".join(f"{n} {b['top1']:.3f}" for n, b in t["baselines"].items()) + f"   model {t['top1_model']:.3f}")
    print(f"Shuffled labels        mean {control['top1_mean']:.3f}, range {control['top1_min']:.3f} to {control['top1_max']:.3f} over {control['repeats']} runs")
    print(f"AUC {t['auc']:.3f}   Brier {t['brier']:.4f}   calibration error {t['ece_top_suggestions']:.4f} on top suggestions")
    if "preselected_threshold" in t:
        s = t["preselected_threshold"]
        print(f"Threshold {s['threshold']:.2f}, chosen on validation: {s['precision']:.3f} correct, {s['coverage']:.1%} of queries answered")


if __name__ == "__main__":
    main()
