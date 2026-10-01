"""Adapter for the unmodified external BARGAIN package; all proxies run on CPU."""
from __future__ import annotations
import time
import numpy as np
from BARGAIN import BARGAIN_A, Oracle, Proxy
from estimators import aggregate

class CachedProxy(Proxy):
    """Batch lookup provider for precomputed CPU tree predictions, with ID cache semantics."""
    def __init__(self, labels: np.ndarray, confidence: np.ndarray) -> None:
        super().__init__(verbose=False, max_workers=1)
        self.labels = np.asarray(labels)
        self.confidence = np.asarray(confidence)

    def get_preds_and_scores(self, indxs, data_records):
        # BARGAIN first scores ALL IDs. Subsequent requests use the ID cache,
        # exactly as AbstractModels.Proxy does, regardless of record ordering.
        ids = np.asarray(indxs, dtype=int)
        return self.labels[ids], self.confidence[ids]


class CachedOracle(Oracle):
    """Oracle lookup with cache-equivalent accounting; no unqueried labels returned."""
    def __init__(self, labels: np.ndarray) -> None:
        super().__init__(verbose=False, max_workers=1)
        self.labels = np.asarray(labels)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.queried = np.zeros(len(self.labels), bool)
        self.calibrated = np.zeros(len(self.labels), bool)
        self.calibration_calls = []

    def is_answer_correct(self, data_indxs, data_records, proxy_output_at_indxs):
        ids = np.asarray(data_indxs, dtype=int)
        if not np.array_equal(ids, np.asarray(data_records, dtype=int)):
            raise AssertionError("Calibration record/ID mismatch")
        self.queried[ids] = True
        self.calibrated[ids] = True
        self.calibration_calls.append(int(self.queried.sum()))
        return self.labels[ids] == np.asarray(proxy_output_at_indxs)

    def get_pred(self, data_records, indxs=None):
        ids = np.asarray(indxs, dtype=int)
        if not np.array_equal(ids, np.asarray(data_records, dtype=int)):
            raise AssertionError("Final oracle record/ID mismatch")
        self.queried[ids] = True
        return self.labels[ids]

    def get_number_preds(self):
        return int(self.queried.sum())


def run_bargain(labels, values, method, train, remaining, positive, target, delta, seed):
    predictions = (positive >= 0.5).astype(int)
    confidence = np.maximum(positive, 1 - positive)
    proxy = CachedProxy(predictions, confidence)
    oracle = CachedOracle(labels[remaining])
    start = time.perf_counter()
    engine = BARGAIN_A(proxy, oracle, target=target, delta=delta, M=20, verbose=False, seed=seed)
    answer, used = engine.process(np.arange(len(remaining)), return_oracle_usage=True)
    routing_s = time.perf_counter() - start
    answer, used = np.asarray(answer, int), np.asarray(used, bool)
    if not np.array_equal(used, oracle.queried):
        raise AssertionError("Returned oracle usage differs from cache union")
    if not np.array_equal(answer, np.where(used, labels[remaining], predictions)):
        raise AssertionError("BARGAIN output identity mismatch")
    final = np.empty(len(labels), int)
    final[train], final[remaining] = labels[train], answer
    result = {
        "estimator": "bargain_at", "at_target": target, "delta": delta,
        "estimated_agg": aggregate(final, values, method),
        "train_oracle_rows": len(train),
        "calibration_oracle_rows": int(oracle.calibrated.sum()),
        "final_extra_oracle_rows": int((oracle.queried & ~oracle.calibrated).sum()),
        "audit_oracle_rows": 0,
        "total_oracle_rows": len(train) + int(used.sum()),
        "remaining_row_agreement": float(np.mean(answer == labels[remaining])),
        "full_row_agreement": float(np.mean(final == labels)),
        "native_at_target_met": bool(np.mean(answer == labels[remaining]) >= target),
        "routing_cpu_seconds": routing_s,
    }
    return result, oracle.calibration_calls
