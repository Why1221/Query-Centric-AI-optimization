"""Compute rm@k accuracy for k ∈ [1, 32] over N random seeds.

For each prompt:
  1. uniformly sample k of the 32 candidates without replacement
  2. score them with the pre-computed RM scores, take argmax
  3. evaluate the chosen candidate's eval_key value

Outputs mean and std accuracy per k across seeds, written as CSV.

Usage:
    python src/compute_rmk.py \
        --input results/qwen3_8b_nothink/code/data/code_mbpp_scored_n32.json \
        --eval-key correctness \
        --seeds 500 \
        --output figures/final_results/rmk_qwen3_mbpp.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List

import numpy as np


def load_data(path: Path):
    data = json.load(open(path))
    rm_matrix = []
    eval_matrix = []
    max_cand = 0
    for p in data:
        rms = [r.get("rm_score", 0.0) for r in p["responses"]]
        ev = [r.get("eval_value", 0.0) for r in p["responses"]]
        rm_matrix.append(rms)
        eval_matrix.append(ev)
        max_cand = max(max_cand, len(rms))
    return data, max_cand


def build_arrays(data, eval_key: str, score_key: str = "rm_score"):
    """Return (rm, ev, n_cand) arrays of shape (N_prompts, max_cand) with NaN padding."""
    N = len(data)
    max_c = max(len(p["responses"]) for p in data)
    rm = np.full((N, max_c), np.nan, dtype=np.float64)
    ev = np.full((N, max_c), np.nan, dtype=np.float64)
    n_cand = np.zeros(N, dtype=np.int32)
    for i, p in enumerate(data):
        for j, r in enumerate(p["responses"]):
            rv = r.get(score_key)
            ek = r.get(eval_key)
            rm[i, j] = float(rv) if rv is not None else np.nan
            ev[i, j] = float(ek) if ek is not None else np.nan
        n_cand[i] = len(p["responses"])
    return rm, ev, n_cand


def rmk_all_k(rm: np.ndarray, ev: np.ndarray, k_min: int, k_max: int, seeds: int):
    """Vectorized: for each seed, permute columns once, compute all k values.

    Assumes ALL prompts have the same number of candidates (typical: 32).
    Returns dict k -> (mean, std, p25, p75) across seeds.
    """
    N, C = rm.shape
    results = {k: np.empty(seeds, dtype=np.float64) for k in range(k_min, k_max + 1)}
    master = np.random.default_rng(12345)
    seed_ints = master.integers(0, 2**31 - 1, size=seeds)
    row_idx = np.arange(N)[:, None]
    for s_i, sd in enumerate(seed_ints):
        rng = np.random.default_rng(int(sd))
        perm = np.argsort(rng.random((N, C)), axis=1)
        rm_perm = np.take_along_axis(rm, perm, axis=1)
        for k in range(k_min, k_max + 1):
            top = rm_perm[:, :k]
            local_best = np.nanargmax(top, axis=1)
            global_best = perm[row_idx[:, 0], local_best]
            vals = ev[row_idx[:, 0], global_best]
            vals = np.where(np.isnan(vals), 0.0, vals)
            results[k][s_i] = float(vals.mean())
    out = {}
    for k, arr in results.items():
        out[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1) if seeds > 1 else 0.0),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+",
                    help="one or more scored_n32.json files; multiple inputs are concatenated (prompts stacked)")
    ap.add_argument("--eval-key", required=True, help="correctness / ultraRM_score / accuracy / etc")
    ap.add_argument("--score-key", default="rm_score",
                    help="field name holding the RM score (default 'rm_score'; for unified data use 'score')")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=32)
    ap.add_argument("--output", required=True, help="CSV output path")
    args = ap.parse_args()

    t0 = time.time()
    rm_list, ev_list = [], []
    total_prompts = 0
    for inp in args.input:
        data = json.load(open(inp))
        rm_i, ev_i, _ = build_arrays(data, args.eval_key, score_key=args.score_key)
        rm_list.append(rm_i); ev_list.append(ev_i)
        total_prompts += rm_i.shape[0]
        print(f"[rmk] loaded {rm_i.shape[0]} prompts from {inp}")
    # Align column counts (nan-pad to max)
    max_c = max(x.shape[1] for x in rm_list)
    def pad(a):
        if a.shape[1] == max_c: return a
        pad_w = max_c - a.shape[1]
        return np.concatenate([a, np.full((a.shape[0], pad_w), np.nan)], axis=1)
    rm = np.concatenate([pad(x) for x in rm_list], axis=0)
    ev = np.concatenate([pad(x) for x in ev_list], axis=0)
    N = rm.shape[0]
    print(f"[rmk] total {N} prompts  eval_key={args.eval_key}  seeds={args.seeds}  k=[{args.k_min},{args.k_max}]")

    t1 = time.time()
    results = rmk_all_k(rm, ev, args.k_min, args.k_max, args.seeds)
    print(f"[rmk] ran {args.seeds} seeds across k=[{args.k_min},{args.k_max}] in {time.time()-t1:.1f}s")
    rows = []
    for k in range(args.k_min, args.k_max + 1):
        r = results[k]
        saving = 1.0 - k / 32.0
        rows.append({
            "k": k,
            "mean_acc": r["mean"],
            "std_acc": r["std"],
            "p25_acc": r["p25"],
            "p75_acc": r["p75"],
            "rm_saving_pct": saving * 100.0,
        })
        print(f"  k={k:>2}  mean={r['mean']:.4f}  std={r['std']:.4f}  p25={r['p25']:.4f}  p75={r['p75']:.4f}  saving={saving*100:5.1f}%")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "mean_acc", "std_acc", "p25_acc", "p75_acc", "rm_saving_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"[rmk] wrote {out} in {time.time()-t0:.1f}s total")


if __name__ == "__main__":
    main()
