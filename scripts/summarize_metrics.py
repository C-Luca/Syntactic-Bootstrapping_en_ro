#!/usr/bin/env python
"""
Aggregate per-trial scores from run_inference.py into one metrics table.

Reads  results/<model>/<dataset>_scores.csv for every model folder
Writes results/<dataset>_metrics.csv  (long format, one row per cell)

Cells: model x language x eval_type x condition x num_shots, where condition and
num_shots also have an "all" level (pooled). Each row has n and the accuracy
under every scoring rule, with 95% Wilson confidence intervals.

Usage:
    python scripts/summarize_metrics.py                      # benchmark_main
    python scripts/summarize_metrics.py --dataset sanity_check

To get all per-trial scores in one DataFrame (e.g. for regressions):
    from summarize_metrics import load_scores; df = load_scores("benchmark_main")
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CONDITION_ORDER = ["syntax_rich_informative", "syntax_rich_ambiguous", "cue_conflict",
                   "constituent_scrambled", "constituent_scrambled_ambiguous",
                   "word_scrambled", "word_scrambled_ambiguous",
                   "bow_inflected", "bow_inflected_ambiguous",
                   "bow_lemmatized", "bow_lemmatized_ambiguous", "all"]
METRICS = {  # output name -> per-trial column
    "acc_sum": "correct_sum",
    "acc_mean": "correct_mean",
    "acc_pmi": "correct_pmi",
    "acc_nocontext_sum": "null_correct_sum",
    "acc_nocontext_mean": "null_correct_mean",
}


def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def load_scores(dataset: str) -> pd.DataFrame:
    """Stack every model's per-trial scores for one dataset."""
    files = sorted((REPO_ROOT / "results").glob(f"*/{dataset}_scores.csv"))
    if not files:
        raise SystemExit(f"[ERROR] no results/*/{dataset}_scores.csv found")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="benchmark_main")
    args = ap.parse_args()

    df = load_scores(args.dataset)
    df["num_shots"] = df["num_shots"].astype(str)

    keys = ["model", "language", "eval_type", "condition", "num_shots"]
    frames = []
    for pool_cond in (False, True):
        for pool_shots in (False, True):
            d = df.copy()
            if pool_cond:
                d["condition"] = "all"
            if pool_shots:
                d["num_shots"] = "all"
            frames.append(d)
    d = pd.concat(frames)

    rows = []
    for key, g in d.groupby(keys, sort=False):
        rec = dict(zip(keys, key))
        n = len(g)
        rec["n"] = n
        for name, col in METRICS.items():
            k = g[col].sum()
            lo, hi = wilson(k, n)
            rec[name] = round(k / n, 4)
            rec[f"{name}_ci_low"] = round(lo, 4)
            rec[f"{name}_ci_high"] = round(hi, 4)
        rec["mean_pmi_margin"] = round((g["pmi_valid"] - g["pmi_invalid"]).mean(), 4)
        rec["mean_lp_margin"] = round((g["lp_valid_mean"] - g["lp_invalid_mean"]).mean(), 4)
        rows.append(rec)

    out = pd.DataFrame(rows)
    # Unknown conditions (future dataset versions) are appended rather than dropped.
    order = CONDITION_ORDER + sorted(set(out["condition"]) - set(CONDITION_ORDER))
    out["condition"] = pd.Categorical(out["condition"], order, ordered=True)
    out["num_shots"] = pd.Categorical(out["num_shots"], ["all", "1", "4"], ordered=True)
    out = out.sort_values(["model", "language", "eval_type", "num_shots", "condition"])
    path = REPO_ROOT / "results" / f"{args.dataset}_metrics.csv"
    out.to_csv(path, index=False)
    print(f"[DONE] {path}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
