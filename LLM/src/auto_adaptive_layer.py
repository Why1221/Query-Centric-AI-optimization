"""Adaptive Layer — unified dual-threshold policy with train-only auto config.

Pipeline (see docs/devlog.md v8 for the spec):

  Data: data_unified/<model>/<pipeline>.json — each prompt has 32 candidates,
        each with `score` (operational RM score) and `accuracy` (eval value).
        DECISIONS USE ONLY `score`. `accuracy` is used only to report metrics.

  1. Split prompts: rng(SEED).permutation, first `train_ratio` -> train, rest -> test.
  2. Features: 23-dim generic text features (FastFeatureExtractor).
  3. Tree: DecisionTreeRegressor(max_depth, random_state=SEED) fit on `score`
     (NOT accuracy).
  4. Auto strategy (train-only, rm_score):
        rm_mean = mean(train score)
        general                    -> A
        math/code & rm_mean >= GATE -> B   (strong generator)
        math/code & rm_mean <  GATE -> A   (weak generator, e.g. Mistral)
  5. Thresholds from train tree-predictions (no accuracy):
        std_th = quantile(per-prompt pred-std on train, std_q)
        tau    = quantile(all train pred, tau_q)
        B: std_q=0.99, tau_q=0.5   |   A: std_q=0 (gate off), tau_q=0.6
        (general A uses its own tau_q, default 0.9)
  6. Online dual-threshold per test prompt:
        pred = tree.predict(32 candidates)            # 0 RM calls
        if gate_on and std(pred) < std_th:
            pick = random candidate                   # skip, 0 RM calls
        else:
            survivors = {c | pred[c] >= tau} or all   # candidate filter
            pick = argmax_RM(survivors)               # len(survivors) RM calls

  7. Report: our_acc, full_rm_acc, rm_per_prompt, e2e_savings, vs_knee.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_feature_extractor import FastFeatureExtractor

# ---- Fixed standards (global knobs) --------------------------------------
SEED = 42
RM_MEAN_GATE = 6.5          # rm_mean threshold separating strong vs weak (Skywork scale)
STRATEGY_B_STD_Q = 0.99     # variance-gate quantile for strong cells
STRATEGY_B_TAU_Q = 0.50     # candidate-filter quantile for strong cells
STRATEGY_A_TAU_Q = 0.60     # candidate-filter quantile for weak (math/code) cells
GENERAL_TAU_Q_DEFAULT = 0.90

_FE = FastFeatureExtractor()
_FEATURE_NAMES = list(FastFeatureExtractor.FEATURE_NAMES)


# ---- Data loading + feature cache ----------------------------------------
def load_cell(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return X(features), yc(accuracy), yr(score), pid(prompt id), n_prompts."""
    data = json.load(open(path))
    X, yc, yr, pid = [], [], [], []
    for i, p in enumerate(data):
        for r in p["responses"]:
            f = _FE.extract(r.get("text", ""))
            X.append([f[n] for n in _FEATURE_NAMES])
            sc = r.get("score")
            ac = r.get("accuracy")
            yr.append(float(sc) if sc is not None else 0.0)
            yc.append(float(ac) if ac is not None else 0.0)
            pid.append(i)
    return (np.asarray(X, np.float32), np.asarray(yc, np.float32),
            np.asarray(yr, np.float32), np.asarray(pid, np.int32), len(data))


def _groups(pids_subset, pid_all) -> Dict[int, np.ndarray]:
    sel = set(int(x) for x in pids_subset)
    g: Dict[int, list] = {}
    for i, p in enumerate(pid_all):
        pp = int(p)
        if pp in sel:
            g.setdefault(pp, []).append(i)
    return {k: np.asarray(v) for k, v in g.items()}


# ---- Auto config ----------------------------------------------------------
def choose_strategy(pipeline: str, rm_mean: float) -> str:
    """A or B, train-only (rm_mean), eval-type aware. Returns 'A' or 'B'."""
    if pipeline == "general":
        return "A"
    return "B" if rm_mean >= RM_MEAN_GATE else "A"


def strategy_quantiles(strategy: str, pipeline: str,
                       general_tau_q: float = GENERAL_TAU_Q_DEFAULT) -> Tuple[float, float]:
    """Return (std_q, tau_q). std_q==0 means variance gate OFF (pure A)."""
    if pipeline == "general":
        return 0.0, general_tau_q
    if strategy == "B":
        return STRATEGY_B_STD_Q, STRATEGY_B_TAU_Q
    return 0.0, STRATEGY_A_TAU_Q


# ---- Online dual-threshold policy ----------------------------------------
def apply_policy(pred: np.ndarray, yr: np.ndarray, yc: np.ndarray,
                 groups: Dict[int, np.ndarray], std_th: float, tau: float,
                 gate_on: bool, rng_seed: int = 0) -> Tuple[float, float]:
    """Return (mean accuracy, mean RM calls per prompt)."""
    acc_sum = 0.0
    calls = 0
    rb = np.random.default_rng(rng_seed)
    n = len(groups)
    for g in groups.values():
        if gate_on and (np.std(pred[g]) if len(g) >= 2 else 0.0) < std_th:
            pick = int(rb.choice(g))                       # variance gate -> skip
        else:
            surv = g[pred[g] >= tau]
            if len(surv) == 0:
                surv = g
            calls += len(surv)                             # candidate filter -> RM survivors
            pick = int(surv[int(np.argmax(yr[surv]))])
        acc_sum += float(yc[pick])
    return acc_sum / n, calls / n


# ---- One cell -------------------------------------------------------------
def run_cell(path: Path, pipeline: str, train_ratio: float, max_depth, *,
             general_tau_q: float = GENERAL_TAU_Q_DEFAULT) -> Dict:
    X, yc, yr, pid, n_p = load_cell(path)
    perm = np.random.default_rng(SEED).permutation(n_p)
    n_tr = int(round(n_p * train_ratio))
    tr_pids, te_pids = perm[:n_tr], perm[n_tr:]
    mask_tr = np.isin(pid, tr_pids)

    Xt, yrt = X[mask_tr], yr[mask_tr]
    g_tr = _groups(tr_pids, pid)
    g_te = _groups(te_pids, pid)

    # 4. auto strategy
    rm_mean = float(yrt.mean())
    strategy = choose_strategy(pipeline, rm_mean)
    std_q, tau_q = strategy_quantiles(strategy, pipeline, general_tau_q)

    # 3. tree on score
    depth = None if (max_depth in (0, "unlimited", None)) else int(max_depth)
    tree = DecisionTreeRegressor(max_depth=depth, random_state=SEED)
    tree.fit(Xt, yrt)
    pred = tree.predict(X)

    # 5. thresholds from TRAIN predictions
    if std_q > 0:
        prompt_pred_std = np.asarray([np.std(pred[g]) for g in g_tr.values() if len(g) >= 2])
        std_th = float(np.quantile(prompt_pred_std, std_q))
        gate_on = True
    else:
        std_th = -1.0
        gate_on = False
    tau = float(np.quantile(pred[mask_tr], tau_q))

    # 6. apply on test
    acc, rmp = apply_policy(pred, yr, yc, g_te, std_th, tau, gate_on)

    # 7. metrics
    full = float(np.mean([yc[g[int(np.argmax(yr[g]))]] for g in g_te.values()]))
    e2e = 1.0 - (train_ratio * 32 + (1 - train_ratio) * rmp) / 32.0

    return {
        "pipeline": pipeline, "strategy": strategy,
        "tier": ("strong" if (pipeline != "general" and rm_mean >= RM_MEAN_GATE)
                 else ("weak" if pipeline != "general" else "-")),
        "rm_mean": round(rm_mean, 2), "train_ratio": train_ratio,
        "max_depth": "unlimited" if depth is None else depth,
        "std_q": std_q, "tau_q": tau_q,
        "std_th": round(std_th, 4), "tau": round(tau, 4),
        "our_acc": round(acc, 4), "full_rm_acc": round(full, 4),
        "rm_per_prompt": round(rmp, 2), "e2e_savings_pct": round(e2e * 100, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_unified")
    ap.add_argument("--models", nargs="+",
                    default=["qwen3_8b_nothink", "llama31_8b", "mistral7b_v03", "qwen3_32b_nothink"])
    ap.add_argument("--pipelines", nargs="+", default=["math", "code", "general"])
    ap.add_argument("--config", default="figures/final_results/adaptive_layer_final.csv",
                    help="CSV providing per-cell train_ratio, max_depth, general A_q (else defaults)")
    ap.add_argument("--knee", default="figures/final_results/knee_points.csv")
    ap.add_argument("--output", default="figures/final_results/adaptive_layer_auto.csv")
    args = ap.parse_args()

    base = Path("/home/dev_admin/AdaptiveLayer")
    # per-cell train_ratio / max_depth / general tau_q from config (else defaults)
    cfg = {}
    cfg_path = base / args.config
    if cfg_path.exists():
        for r in csv.DictReader(open(cfg_path)):
            cfg[(r["model"], r["pipeline"])] = r
    knee = {}
    kp = base / args.knee
    if kp.exists():
        for r in csv.DictReader(open(kp)):
            knee[(r["model"], r["pipeline"])] = (int(r["knee_k"]), float(r["mean_acc_at_knee"]))

    rows = []
    for model in args.models:
        for pipe in args.pipelines:
            path = base / args.data_root / model / f"{pipe}.json"
            if not path.exists():
                print(f"[skip] {path}")
                continue
            c = cfg.get((model, pipe), {})
            tr = float(c.get("train_ratio", 0.10))
            md = c.get("max_depth", 10)
            gtq = float(c["A_q"]) if (pipe == "general" and c.get("A_q")) else GENERAL_TAU_Q_DEFAULT
            res = run_cell(path, pipe, tr, md, general_tau_q=gtq)
            res = {"model": model, **res}
            res["rm_used"] = "Skywork-V2-Qwen3-8B" if pipe != "general" else "UltraRM-13b"
            if (model, pipe) in knee:
                kk, ka = knee[(model, pipe)]
                res["knee_acc"] = ka
                res["vs_knee"] = round(res["our_acc"] - ka, 4)
            rows.append(res)
            print(f"{model+'/'+pipe:<26} {res['strategy']} {res['tier']:<7} "
                  f"std_q={res['std_q']} tau_q={res['tau_q']} | "
                  f"acc={res['our_acc']:.4f} full={res['full_rm_acc']:.4f} "
                  f"rm/p={res['rm_per_prompt']:.2f} E2E={res['e2e_savings_pct']:.1f}% "
                  f"vsKnee={res.get('vs_knee','-')}")

    out = base / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "pipeline", "strategy", "tier", "rm_mean", "train_ratio",
              "max_depth", "std_q", "tau_q", "std_th", "tau",
              "our_acc", "full_rm_acc", "rm_per_prompt", "e2e_savings_pct",
              "knee_acc", "vs_knee", "rm_used"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()