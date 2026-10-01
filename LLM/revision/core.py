"""Fixed-pool RM selection and paired evaluation kernels."""
from __future__ import annotations
import hashlib
import time
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from auto_adaptive_layer import choose_strategy, strategy_quantiles
from fast_feature_extractor import FastFeatureExtractor

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pool(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Strictly validate inputs; match canonical float32 score representation."""
    start = time.perf_counter()
    data = json.loads(path.read_text())
    if not isinstance(data,list) or not data or {len(p["responses"]) for p in data} != {32}:
        raise ValueError(f"Expected nonempty N=32 pool: {path}")
    if any(not isinstance(p.get('prompt'),str) or any(not isinstance(r.get('text'),str)
           or not isinstance(r.get('score'),(int,float)) or not isinstance(r.get('accuracy'),(int,float))
           for r in p['responses']) for p in data):
        raise ValueError(f'Expected prompt/text strings and numeric score/accuracy: {path}')
    scores = np.asarray([[r["score"] for r in p["responses"]] for p in data], float)
    quality = np.asarray([[r["accuracy"] for r in p["responses"]] for p in data], float)
    if not np.isfinite(scores).all() or not np.isfinite(quality).all():
        raise ValueError(f"Missing or nonfinite score/accuracy: {path}")
    read_seconds = time.perf_counter() - start
    start = time.perf_counter()
    features = FastFeatureExtractor().extract_batch(
        [r["text"] for p in data for r in p["responses"]])
    feature_seconds = time.perf_counter() - start
    metadata = {
        "path": str(path), "sha256": sha256(path), "prompts": len(data),
        "candidates_per_prompt": 32,
        "datasets": dict(Counter(p.get("dataset", "unknown") for p in data)),
        "duplicate_prompt_texts": len(data) - len({p["prompt"] for p in data}),
        "eval_identical_to_score": bool(np.array_equal(scores, quality)),
        "float32_changed_values": int(np.count_nonzero(scores != scores.astype(np.float32))),
        "json_read_seconds": read_seconds, "feature_seconds": feature_seconds,
    }
    return features.reshape(len(data), 32, -1), scores.astype(np.float32), quality.astype(np.float32), metadata


def pm_select(pred: np.ndarray, scores: np.ndarray, std_th: float, tau: float,
              gate_on: bool, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Selections, charged RM rows, branch, and whether best was pruned.

    Candidate IDs are original row positions. Equal scores choose smallest ID,
    matching canonical argmax over ordered survivors. Ties are audited separately.
    """
    rng = np.random.default_rng(seed)
    n, width = scores.shape
    picks = np.empty(n, int)
    calls = np.zeros(n, int)
    branches = np.empty(n, dtype="U16")
    best_pruned = np.zeros(n, bool)
    for i in range(n):
        if gate_on and np.std(pred[i]) < std_th:
            picks[i] = rng.choice(width)
            branches[i] = "skip"
            continue
        survivors = np.flatnonzero(pred[i] >= tau)
        branches[i] = "filter"
        if not len(survivors):
            survivors = np.arange(width)
            branches[i] = "fallback"
        calls[i] = len(survivors)
        picks[i] = survivors[np.argmax(scores[i, survivors])]
        best_pruned[i] = not np.any(scores[i, survivors] == scores[i].max())
    return picks, calls, branches, best_pruned


def replay_eq4(scores: np.ndarray, seed: int, delta: float = 0.05
               ) -> tuple[np.ndarray, np.ndarray]:
    """Literal k=1 Eq.4, at first qualifying step m>=2, sampling without replacement.

    Only revealed scores affect stopping. A new winner improves by <= delta,
    or any non-improvement, stops immediately. This is an empirical heuristic.
    """
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    rng = np.random.default_rng(seed)
    n, width = scores.shape
    picks = np.empty(n, int)
    calls = np.empty(n, int)
    for i in range(n):
        order = rng.permutation(width)
        best = int(order[0])
        count = 1
        for count, candidate in enumerate(order[1:], 2):
            old_score = float(scores[i, best])
            score = float(scores[i, candidate])
            if score > old_score or (score == old_score and candidate < best):
                best = int(candidate)
            if abs(float(scores[i, best]) - old_score) <= delta:
                break
        picks[i], calls[i] = best, count
    return picks, calls


def uniform_budget(scores: np.ndarray, total_calls: int, seed: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Exact total TEST inference budget, allocated independently of scores.

    Floor/ceil allocation supports fractional calls/prompt, including zero.
    Zero-call prompts return a uniform random candidate without reading its score.
    This matches PM inference cost, not its training-inclusive cost.
    """
    n, width = scores.shape
    if not 0 <= total_calls <= n * width:
        raise ValueError("Invalid oracle budget")
    rng = np.random.default_rng(seed)
    base, extra = divmod(total_calls, n)
    calls = np.full(n, base, int)
    calls[rng.permutation(n)[:extra]] += 1
    picks = np.empty(n, int)
    for i, count in enumerate(calls):
        if count == 0:
            picks[i] = rng.integers(width)
        else:
            subset = np.sort(rng.choice(width, count, replace=False))
            picks[i] = subset[np.argmax(scores[i, subset])]
    return picks, calls


def metric_vectors(scores: np.ndarray, quality: np.ndarray, picks: np.ndarray,
                   calls: np.ndarray) -> dict[str, np.ndarray]:
    row = np.arange(len(scores))
    full = np.argmax(scores, axis=1)
    best_scores = scores[row, full].astype(float)
    chosen_scores = scores[row, picks].astype(float)
    return {
        "quality": quality[row, picks].astype(float),
        "full_quality": quality[row, full].astype(float),
        "quality_delta": quality[row, picks].astype(float) - quality[row, full].astype(float),
        "top1_id_agreement": (picks == full).astype(float),
        "top1_score_agreement": (chosen_scores == best_scores).astype(float),
        "rm_regret": best_scores - chosen_scores,
        "rm_calls_per_prompt": calls.astype(float),
    }


def bootstrap_means(vectors: dict[str, np.ndarray], repeats: int, seed: int) -> dict:
    """Paired prompt bootstrap conditional on one split, fitted tree and run.

    Entire prompts are resampled; candidates are never treated as independent.
    These intervals do not measure training or new-generation uncertainty.
    """
    keys = list(vectors)
    values = np.column_stack([vectors[k] for k in keys])
    rng = np.random.default_rng(seed)
    estimates = np.empty((repeats, len(keys)))
    for start in range(0, repeats, 50):
        stop = min(start + 50, repeats)
        indices = rng.integers(len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[indices].mean(axis=1)
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {f"{key}_ci_{side}": float(bounds[j, i])
            for i, key in enumerate(keys) for j, side in enumerate(("low", "high"))}


def rmk_curve(scores: np.ndarray, quality: np.ndarray, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(scores.shape), axis=1)
    row = np.arange(len(scores))
    best = order[:, 0].copy()
    result = []
    for k in range(1, scores.shape[1] + 1):
        candidate = order[:, k - 1]
        improve = (scores[row, candidate] > scores[row, best]) | (
            (scores[row, candidate] == scores[row, best]) & (candidate < best))
        best[improve] = candidate[improve]
        result.append({"k": k, **{key: float(v.mean()) for key, v in
                       metric_vectors(scores, quality, best, np.full(len(scores), k)).items()}})
    return result

def unique_texts(texts: list[str]) -> tuple[list[str], np.ndarray]:
    lookup = {}
    ids = np.asarray([lookup.setdefault(t, len(lookup)) for t in texts], dtype=int)
    return list(lookup), ids


def make_regressor(name: str, depth: int | None):
    if name == 'dt':
        return DecisionTreeRegressor(max_depth=depth, random_state=42)
    if name == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=1., solver='cholesky'))
    if name == 'xgb':
        from xgboost import XGBRegressor
        return XGBRegressor(objective='reg:squarederror', n_estimators=100,
            max_depth=6, learning_rate=.1, tree_method='hist', device='cpu',
            n_jobs=4, random_state=42, subsample=1., colsample_bytree=1.)
    raise ValueError(name)


def calibrate(pred: np.ndarray, scores: np.ndarray, train: np.ndarray,
              pipeline: str, cfg: dict) -> tuple[float, float, bool]:
    strategy = choose_strategy(pipeline, float(scores[train].mean()))
    sq, tq = strategy_quantiles(strategy, pipeline, float(cfg.get('A_q') or .9))
    std = float(np.quantile(np.std(pred[train], axis=1), sq)) if sq else -1.
    return std, float(np.quantile(pred[train], tq)), sq > 0
