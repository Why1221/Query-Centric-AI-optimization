"""Shared cached labels with both execution orders checked."""
from __future__ import annotations
import time
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from estimators import aggregate, relative_error, aqp_trial

class SampleOracle:
    """Request missing rows only, and expose no unlabeled values to estimation."""
    def __init__(self, labels: np.ndarray):
        self.__labels = np.asarray(labels, dtype=int)
        self.__cache = np.full(len(labels), -1, dtype=int)
        self.known = np.zeros(len(labels), dtype=bool)
        self.calls = 0

    def request(self, ids: np.ndarray) -> np.ndarray:
        unique = np.unique(ids)
        missing = unique[~self.known[unique]]
        self.__cache[missing] = self.__labels[missing]
        self.known[missing] = True
        self.calls += len(missing)
        return self.read(ids)

    def read(self, ids: np.ndarray) -> np.ndarray:
        if not self.known[ids].all():
            raise ValueError("Unqueried labels cannot enter estimation")
        return self.__cache[ids].copy()

def draw_schedule(n: int, seed: int, rounds: int = 25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(n, max(1, round(.01*n)), replace=True)
                     for _ in range(rounds)])


def pm_plan(known: np.ndarray, prob: np.ndarray, settings: dict,
            seed: int, helper) -> dict:
    rest = np.flatnonzero(~known)
    excluded = rest[(1-prob[rest]) >= settings["threshold"]]
    confirm = rest[(1-prob[rest]) < settings["threshold"]]
    count = helper.sample_pct_to_rows(settings["audit_sample_pct"], len(excluded)) if len(excluded) else 0
    audit = np.sort(np.random.default_rng(seed).choice(excluded, count, replace=False))
    return dict(initial=np.flatnonzero(known), confirm=confirm, audit=audit,
                excluded_size=len(excluded), requests=np.r_[confirm, audit])


def first_path(known: np.ndarray, pm_ids: np.ndarray, aqp_ids: np.ndarray) -> str:
    pm_count = int((~known[np.unique(pm_ids)]).sum())
    aqp_count = int((~known[np.unique(aqp_ids)]).sum())
    return "pm" if pm_count < aqp_count else "aqp"


def pm_output(cache: SampleOracle, plan: dict, values: np.ndarray | None,
              method: str, helper) -> float:
    cache.request(plan["requests"])
    exact = np.r_[plan["initial"], plan["confirm"]]
    audit = plan["audit"]
    result = helper.estimate_aggregate_with_audit(
        method=method, confirmed_labels=cache.read(exact),
        confirmed_values=None if values is None else values[exact],
        audit_labels=cache.read(audit), audit_values=None if values is None else values[audit],
        trusted_negative_pool_size=plan["excluded_size"])
    count = result["confirmed_count_component"]+result["audit_estimated_count_component"]
    return float("nan") if method == "AVG" and count == 0 else float(result["estimated_agg"])


def aqp_output(cache: SampleOracle, draws: np.ndarray,
               values: np.ndarray | None, method: str, helper) -> float:
    estimates = [helper.compute_draw_estimate(
        cache.request(ids), None if values is None else values[ids],
        method, len(ids), len(cache.known)) for ids in draws]
    finite = np.asarray(estimates)[np.isfinite(estimates)]
    return float(finite.mean()) if len(finite) else float("nan")


def execute_order(cache: SampleOracle, plan: dict, draws: np.ndarray,
                  values: np.ndarray | None, method: str, helper, s1, first: str) -> dict:
    outputs = {}
    for path in [first, "aqp" if first == "pm" else "pm"]:
        outputs[path] = (pm_output(cache, plan, values, method, helper) if path == "pm"
                         else aqp_output(cache, draws, values, method, s1))
        outputs[path+"_completion_rows"] = cache.calls
    outputs["first_rows"] = outputs[first+"_completion_rows"]
    outputs["union_rows"] = cache.calls
    return outputs


def replay(query: int, x: np.ndarray, labels: np.ndarray, values: np.ndarray | None,
           method: str, settings: dict, helper, s1, repeats: int) -> list[dict]:
    rows = []
    n = len(labels)
    for index in range(40, 40+repeats):
        seed = 42+query*1000000+index
        draws = draw_schedule(n, seed)
        pilot_rounds = 10 if query == 54 else 5
        pilot = np.unique(draws[:pilot_rounds])
        cache = SampleOracle(labels)
        y = cache.request(pilot)
        start = time.perf_counter()
        tree = DecisionTreeClassifier(class_weight="balanced", max_depth=None,
                                      min_samples_leaf=settings["min_samples_leaf"], random_state=seed+7919)
        tree.fit(x[pilot], y)
        fit_seconds = time.perf_counter()-start
        start = time.perf_counter()
        scores = tree.predict_proba(x)
        prob = scores[:, list(tree.classes_).index(1)] if 1 in tree.classes_ else np.zeros(n)
        predict_seconds = time.perf_counter()-start
        plan = pm_plan(cache.known, prob, settings, seed+15485863, helper)
        first = first_path(cache.known, plan["requests"], draws.ravel())
        pm_rows = len(pilot)+len(plan["requests"])
        aqp_rows = len(np.unique(draws))
        outputs = execute_order(cache, plan, draws, values, method, helper, s1, first)
        reverse = SampleOracle(labels)
        reverse.request(pilot)
        other = execute_order(reverse, plan, draws, values, method, helper, s1,
                              "aqp" if first == "pm" else "pm")
        for key in ["pm", "aqp", "union_rows"]:
            np.testing.assert_allclose(outputs[key], other[key], equal_nan=True, rtol=1e-12)
        # Independent original replay is evaluated only after all execution decisions.
        reference = aqp_trial(labels, values, method, seed, s1)[-1]
        np.testing.assert_allclose(outputs["aqp"], reference["estimated_agg"], equal_nan=True, rtol=1e-12)
        assert aqp_rows == reference["total_oracle_rows"]
        assert outputs["first_rows"] == min(pm_rows, aqp_rows)
        assert outputs["union_rows"] == len(np.union1d(draws, plan["requests"]))
        truth = aggregate(labels, values, method)
        row = dict(query=query, seed_index=index, seed=seed, n_rows=n, aggregate=method,
                   pilot_rounds=pilot_rounds, pilot_rows=len(pilot), confirmation_rows=len(plan["confirm"]),
                   audit_rows=len(plan["audit"]), pm_rows=pm_rows, aqp_rows=aqp_rows,
                   first_path=first, first_rows=outputs["first_rows"], union_rows=outputs["union_rows"],
                   continuation_rows=outputs["union_rows"]-outputs["first_rows"],
                   saved_rows=pm_rows+aqp_rows-outputs["union_rows"],
                   fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                   aqp_original_parity=True, completion_order_parity=True, truth=truth)
        for name in ["pm", "aqp"]:
            row[name+"_estimate"] = outputs[name]
            row[name+"_error_pct"] = relative_error(outputs[name], truth)
            row[name+"_defined"] = bool(np.isfinite(outputs[name]))
        row["first_error_pct"] = row[first+"_error_pct"]
        rows.append(row)
    return rows
