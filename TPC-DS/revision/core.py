"""Portable kernels from the final TPC-DS and revision experiments."""
from __future__ import annotations
import time
import hashlib
import warnings
import numpy as np
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def aggregate(labels: np.ndarray, values: np.ndarray | None, method: str) -> float:
    positive = np.asarray(labels) == 1
    if method == "COUNT":
        return float(positive.sum())
    if method == "SUM":
        return float(values[positive].sum())
    if not positive.any():
        return float("nan")  # An undefined AVG is never counted as successful.
    return float(values[positive].mean())


def relative_error(estimate: float, truth: float) -> float:
    if not np.isfinite(estimate):
        return float("nan")
    if truth == 0:
        return 0.0 if estimate == 0 else float("inf")
    return 100.0 * abs(estimate - truth) / abs(truth)


def fit_shared_proxy(x: np.ndarray, labels: np.ndarray, ntrain: int, seed: int):
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(len(labels), ntrain, replace=False))
    mask = np.ones(len(labels), bool)
    mask[train] = False
    remaining = np.flatnonzero(mask)
    tree = DecisionTreeClassifier(class_weight="balanced", max_depth=None,
                                  min_samples_leaf=10, random_state=seed)
    start = time.perf_counter()
    tree.fit(x[train], labels[train])
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    prob = tree.predict_proba(x[remaining])
    positive = np.zeros(len(remaining))
    for j, label in enumerate(tree.classes_):
        if label == 1:
            positive = prob[:, j]
    predict_s = time.perf_counter() - start
    return train, remaining, positive, rng, fit_s, predict_s

def run_pm(helper, labels, values, method, train, rest, prob, rng, settings):
    start = time.perf_counter()
    trusted = rest[(1 - prob) >= settings["threshold"]]
    confirm = rest[(1 - prob) < settings["threshold"]]
    naudit = helper.sample_pct_to_rows(settings["audit_sample_pct"], len(trusted)) if len(trusted) else 0
    audit = np.sort(rng.choice(trusted, naudit, replace=False))
    confirmed = np.sort(np.concatenate([train, confirm]))
    parts = helper.estimate_aggregate_with_audit(
        method=method, confirmed_labels=labels[confirmed],
        confirmed_values=values[confirmed] if values is not None else None,
        audit_labels=labels[audit], audit_values=values[audit] if values is not None else None,
        trusted_negative_pool_size=len(trusted))
    raw = parts["estimated_agg"]
    # Normalize undefined AVG for ALL methods; never turn an empty AVG into success.
    estimated_count = parts["confirmed_count_component"] + parts["audit_estimated_count_component"]
    estimate = float("nan") if method == "AVG" and estimated_count == 0 else raw
    return dict(estimator="paper_pm_final", at_target=None, estimated_agg=estimate,
                source_raw_estimated_agg=raw, train_oracle_rows=len(train), calibration_oracle_rows=0,
                final_extra_oracle_rows=len(confirm), audit_oracle_rows=len(audit),
                total_oracle_rows=len(train)+len(confirm)+len(audit),
                routing_cpu_seconds=time.perf_counter()-start)


def error_metrics(estimate: float, truth: float) -> dict:
    error = relative_error(estimate, truth)
    return dict(estimated_agg=estimate, true_aggregate=truth, aggregate_error_pct=error,
                aggregate_defined=bool(np.isfinite(estimate)),
                aggregate_within_10pct=bool(np.isfinite(error) and error <= 10))


def remaining_target(full_target: float, n: int, ntrain: int) -> float:
    if not 0 < full_target < 1 or not 0 <= ntrain < n:
        raise ValueError("Invalid population or target")
    value = (full_target * n - ntrain) / (n - ntrain)
    if not 0 < value < 1:
        raise ValueError("Target requires a separate zero-target handling path")
    return value

def aqp_trial(labels: np.ndarray, values: np.ndarray | None, method: str,
              seed: int, helper, rounds: int = 25, draw_pct: float = 1.0) -> list[dict]:
    """Literal S1 estimator, with a boolean union replacing repeated np.unique."""
    n = len(labels)
    draw_size = max(1, min(n, round(n * draw_pct / 100)))
    rng = np.random.default_rng(seed)
    seen = np.zeros(n, bool)
    estimates, rows = [], []
    truth = aggregate(labels, values, method)
    start = time.perf_counter()
    for step in range(1, rounds + 1):
        ids = rng.choice(n, size=draw_size, replace=True)
        seen[ids] = True
        estimate = helper.compute_draw_estimate(labels[ids], None if values is None else values[ids],
                                                method, draw_size, n)
        estimates.append(estimate)
        valid = np.asarray(estimates)[np.isfinite(estimates)]
        mean = float(valid.mean()) if len(valid) else float("nan")
        sigma = float(valid.std(ddof=1)) if len(valid) >= 2 else float("nan")
        halfwidth = 1.96 * sigma / np.sqrt(len(valid)) if len(valid) >= 2 else float("nan")
        relative_width = 100 * halfwidth / abs(mean) if mean != 0 else float("nan")
        error = relative_error(mean, truth)
        rows.append({"sample_round": step, "draw_sample_rows": draw_size,
                     "cumulative_draws": step * draw_size, "valid_draws": len(valid),
                     "total_oracle_rows": int(seen.sum()), "oracle_call_pct": 100 * seen.mean(),
                     "estimated_agg": mean, "true_aggregate": truth,
                     "aggregate_error_pct": error, "aggregate_defined": bool(np.isfinite(mean)),
                     "aggregate_within_10pct": bool(np.isfinite(error) and error <= 10),
                     "halfwidth": halfwidth, "halfwidth_pct": relative_width,
                     "interval_defined": bool(np.isfinite(halfwidth)),
                     "fixed_checkpoint_interval_covers": bool(np.isfinite(halfwidth) and abs(mean-truth) <= halfwidth),
                     "routing_cpu_seconds": time.perf_counter() - start})
    return rows

def fit_logistic(x, labels, train, rest, seed):
    start = time.perf_counter()
    classes = np.unique(labels[train])
    if len(classes) == 1:
        return np.full(len(rest), float(classes[0])), dict(
            fit_seconds=time.perf_counter()-start, predict_seconds=0.,
            iterations=0, constant_model=True, fit_warnings=[], converged=True)
    # Learn scaling from training rows only. Include scaling in CPU timings.
    scaler = StandardScaler()
    z = scaler.fit_transform(x[train])
    model = LogisticRegression(C=1., penalty="l2", solver="lbfgs",
                               class_weight="balanced", max_iter=2000,
                               tol=1e-4, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(z, labels[train])
    fit = time.perf_counter()-start
    start = time.perf_counter()
    positive = model.predict_proba(scaler.transform(x[rest]))[:, list(model.classes_).index(1)]
    predict = time.perf_counter()-start
    return positive, dict(fit_seconds=fit, predict_seconds=predict,
        iterations=int(model.n_iter_.max()), constant_model=False,
        fit_warnings=[str(w.message) for w in caught],
        converged=not any(issubclass(w.category, sklearn.exceptions.ConvergenceWarning) for w in caught))

def plateau_index(widths, window=5, improvement=.05, target=10.) -> int | None:
    """Earliest >target plateau; round 2 is first usable width, index 1."""
    for i in range(window+1,len(widths)):
        before,now=float(widths[i-window]),float(widths[i])
        if np.isfinite(before) and before>0 and np.isfinite(now) and now>target:
            if (before-now)/before<improvement:
                return i
    return None


def noise_labels(labels: np.ndarray, rate: float, order: np.ndarray) -> np.ndarray:
    if not 0<=rate<=1 or not np.array_equal(np.sort(order),np.arange(len(labels))):
        raise ValueError('Invalid noise fraction or permutation')
    noisy=labels.copy();ids=order[:round(rate*len(labels))]
    noisy[ids]=1-noisy[ids]
    return noisy

def adjust_labels_to_target_rate(labels, target_positive_rate, rng):
    labels = np.asarray(labels, dtype=int)
    total_rows = len(labels)
    target_pos = int(round(target_positive_rate * total_rows))
    current_pos = int(labels.sum())
    adjusted_labels = labels.copy()

    if target_pos > current_pos:
        neg_idx = np.where(adjusted_labels == 0)[0]
        flip_idx = rng.choice(neg_idx, size=target_pos - current_pos, replace=False)
        adjusted_labels[flip_idx] = 1
    elif target_pos < current_pos:
        pos_idx = np.where(adjusted_labels == 1)[0]
        flip_idx = rng.choice(pos_idx, size=current_pos - target_pos, replace=False)
        adjusted_labels[flip_idx] = 0

    return adjusted_labels

def compute_draw_estimate(sample_labels, sample_values, method, sample_size, total_rows):
    sample_labels = np.asarray(sample_labels, dtype=int)
    positive_mask = sample_labels == 1
    sample_fraction = sample_size / total_rows

    if method == 'SUM':
        return float(np.asarray(sample_values, dtype=float)[positive_mask].sum() / sample_fraction)
    if method == 'COUNT':
        return float(positive_mask.sum() / sample_fraction)
    if method == 'AVG':
        if positive_mask.sum() == 0:
            return np.nan
        return float(np.asarray(sample_values, dtype=float)[positive_mask].mean())
    raise ValueError(f'Unsupported METHOD: {method}')


def fixed_draw_trial(labels, values, method, seed, helper, batch_pct):
    """Keep exactly the original 20-round draw stream for every batch size.

    Balanced chunks differ by at most one row due to integer rounding. At 1%,
    each chunk is exactly the original notebook's round size.
    """
    n = len(labels)
    total = 20 * max(1, round(n * .01))
    rounds = int(round(20 / batch_pct))
    if rounds < 2 or total < rounds or not np.isclose(rounds * batch_pct, 20):
        raise ValueError("Batch size must divide the fixed nominal 20% budget")
    ids = np.random.default_rng(seed).choice(n, size=total, replace=True)
    chunks = np.array_split(ids, rounds)
    estimates = np.array([
        helper.compute_draw_estimate(labels[c], None if values is None else values[c],
                                     method, len(c), n) for c in chunks
    ])
    valid = estimates[np.isfinite(estimates)]
    estimate = float(valid.mean()) if len(valid) else float("nan")
    halfwidth = float(1.96 * valid.std(ddof=1) / np.sqrt(len(valid))) if len(valid) > 1 else float("nan")
    truth = aggregate(labels, values, method)
    cost = len(np.unique(ids))
    return {
        **error_metrics(estimate, truth),
        "n_rows": n, "rounds": rounds, "cumulative_draws": total,
        "batch_rows_min": min(map(len, chunks)), "batch_rows_max": max(map(len, chunks)),
        "valid_rounds": len(valid), "undefined_round_fraction": 1-len(valid)/rounds,
        "total_oracle_rows": cost, "oracle_call_pct": 100*cost/n,
        "halfwidth_pct": 100*halfwidth/abs(estimate) if estimate else float("nan"),
        "draw_stream_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
    }
