from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple


def rank_indices_by_rm(
    indices: Sequence[int],
    rm_scores: Sequence[Optional[float]],
    pred_scores: Sequence[float],
    lengths: Sequence[int],
) -> List[int]:
    def key(i: int) -> Tuple[float, float, int, int]:
        rm = rm_scores[i] if rm_scores[i] is not None else -math.inf
        return (rm, float(pred_scores[i]), int(lengths[i]), -int(i))

    return sorted(indices, key=key, reverse=True)


def select_candidate_index_rm(
    candidate_indices: Sequence[int],
    rm_scores: Sequence[Optional[float]],
    pred_scores: Sequence[float],
    lengths: Sequence[int],
) -> Optional[int]:
    if not candidate_indices:
        return None
    ranked = rank_indices_by_rm(candidate_indices, rm_scores, pred_scores, lengths)
    return ranked[0] if ranked else None


def percentile(values: Sequence[int], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return float(min(values))
    if q >= 100:
        return float(max(values))
    arr = sorted(values)
    k = (len(arr) - 1) * (q / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(arr[lo])
    frac = k - lo
    return float(arr[lo] + (arr[hi] - arr[lo]) * frac)


def _empty_general_summary() -> Dict[str, float]:
    return {
        "prompt_count": 0,
        "rm_calls_baseline": 0,
        "rm_calls_ours": 0,
        "rm_call_savings": 0.0,
        "rm_call_savings_prededup_only": 0.0,
        "rm_call_savings_tree_only": 0.0,
        "rm_call_penalty_fallback": 0.0,
        "fallback_rate": 0.0,
        "fallback_full_scan_rate": 0.0,
        "fallback_dedup_scan_rate": 0.0,
        "fallback_topm_rate": 0.0,
        "survivors_mean": 0.0,
        "survivors_median": 0.0,
        "survivors_p95": 0.0,
        "prededup_kept_mean": 0.0,
        "tree_pruned_mean": 0.0,
        "rm_baseline_mean": 0.0,
        "rm_ours_mean": 0.0,
        "rm_regret": 0.0,
        "rouge1_baseline": 0.0,
        "rouge1_ours": 0.0,
        "rouge1_delta": 0.0,
        "rouge2_baseline": 0.0,
        "rouge2_ours": 0.0,
        "rouge2_delta": 0.0,
        "rougel_baseline": 0.0,
        "rougel_ours": 0.0,
        "rougel_delta": 0.0,
        "prededup_saved_mean": 0.0,
        "prededup_saved_ratio": 0.0,
        "tree_pruned_ratio_total": 0.0,
        "tree_pruned_ratio_post_dedup": 0.0,
        "prededup_unique_keys_mean": 0.0,
        "prededup_max_group_mean": 0.0,
        "rm_calls_fallback": 0,
        "rm_calls_non_fallback": 0,
    }


def _summarize_general_rows(per_prompt_rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    total = len(per_prompt_rows)
    if total == 0:
        return _empty_general_summary()

    rm_calls_baseline = int(sum(int(r["rm_calls_baseline_prompt"]) for r in per_prompt_rows))
    rm_calls_ours = int(sum(int(r["rm_calls_ours_prompt"]) for r in per_prompt_rows))
    savings = 1.0 - (rm_calls_ours / rm_calls_baseline) if rm_calls_baseline > 0 else 0.0

    total_candidates = 0
    prededup_kept_total = 0
    survivors_before_total = 0
    prededup_kept_vals: List[int] = []
    tree_pruned_vals: List[int] = []
    for r in per_prompt_rows:
        n = int(r.get("N", r.get("rm_calls_baseline_prompt", 0)))
        total_candidates += n

        prededup_mask = r.get("prededup_kept_mask")
        if isinstance(prededup_mask, list) and len(prededup_mask) == n:
            prededup_kept = int(sum(1 for x in prededup_mask if x))
        else:
            prededup_kept = n
        prededup_kept_total += prededup_kept
        prededup_kept_vals.append(prededup_kept)

        survivors_before = int(r.get("survivors_before_fallback", 0))
        survivors_before = max(0, min(survivors_before, prededup_kept))
        survivors_before_total += survivors_before
        tree_pruned_vals.append(max(0, prededup_kept - survivors_before))

    prededup_removed_total = max(0, total_candidates - prededup_kept_total)
    tree_pruned_total = max(0, prededup_kept_total - survivors_before_total)
    fallback_added_total = max(0, rm_calls_ours - survivors_before_total)

    fallback_rate = sum(1 for r in per_prompt_rows if r["fallback_triggered"]) / total
    fallback_full_scan_rate = (
        sum(1 for r in per_prompt_rows if r.get("fallback_triggered") and r.get("fallback_mode_applied") == "full_scan")
        / total
    )
    fallback_dedup_scan_rate = (
        sum(1 for r in per_prompt_rows if r.get("fallback_triggered") and r.get("fallback_mode_applied") == "dedup_scan")
        / total
    )
    fallback_topm_rate = (
        sum(1 for r in per_prompt_rows if r.get("fallback_triggered") and r.get("fallback_mode_applied") == "topm")
        / total
    )

    survivors = [int(r["survivors_before_fallback"]) for r in per_prompt_rows]
    rm_baseline = [float(r["baseline_choice"]["rm"]) for r in per_prompt_rows]
    rm_ours = [float(r["ours_choice"]["rm"]) for r in per_prompt_rows]
    rouge1_baseline = [float(r.get("baseline_choice", {}).get("rouge1", 0.0)) for r in per_prompt_rows]
    rouge1_ours = [float(r.get("ours_choice", {}).get("rouge1", 0.0)) for r in per_prompt_rows]
    rouge2_baseline = [float(r.get("baseline_choice", {}).get("rouge2", 0.0)) for r in per_prompt_rows]
    rouge2_ours = [float(r.get("ours_choice", {}).get("rouge2", 0.0)) for r in per_prompt_rows]
    rougel_baseline = [float(r.get("baseline_choice", {}).get("rougel", 0.0)) for r in per_prompt_rows]
    rougel_ours = [float(r.get("ours_choice", {}).get("rougel", 0.0)) for r in per_prompt_rows]

    unique_vals_raw = [r.get("prededup_groups", {}).get("unique_keys") for r in per_prompt_rows]
    unique_vals = [float(v) for v in unique_vals_raw if v is not None]
    group_vals_raw = [r.get("prededup_groups", {}).get("max_group_size") for r in per_prompt_rows]
    group_vals = [float(v) for v in group_vals_raw if v is not None]

    return {
        "prompt_count": total,
        "rm_calls_baseline": rm_calls_baseline,
        "rm_calls_ours": rm_calls_ours,
        "rm_call_savings": savings,
        "rm_call_savings_prededup_only": prededup_removed_total / total_candidates if total_candidates > 0 else 0.0,
        "rm_call_savings_tree_only": tree_pruned_total / total_candidates if total_candidates > 0 else 0.0,
        "rm_call_penalty_fallback": fallback_added_total / total_candidates if total_candidates > 0 else 0.0,
        "fallback_rate": fallback_rate,
        "fallback_full_scan_rate": fallback_full_scan_rate,
        "fallback_dedup_scan_rate": fallback_dedup_scan_rate,
        "fallback_topm_rate": fallback_topm_rate,
        "survivors_mean": statistics.fmean(survivors) if survivors else 0.0,
        "survivors_median": float(statistics.median(survivors)) if survivors else 0.0,
        "survivors_p95": percentile(survivors, 95.0),
        "prededup_kept_mean": statistics.fmean(prededup_kept_vals) if prededup_kept_vals else 0.0,
        "tree_pruned_mean": statistics.fmean(tree_pruned_vals) if tree_pruned_vals else 0.0,
        "rm_baseline_mean": statistics.fmean(rm_baseline) if rm_baseline else 0.0,
        "rm_ours_mean": statistics.fmean(rm_ours) if rm_ours else 0.0,
        "rm_regret": statistics.fmean([b - o for b, o in zip(rm_baseline, rm_ours)]) if rm_baseline else 0.0,
        "rouge1_baseline": statistics.fmean(rouge1_baseline) if rouge1_baseline else 0.0,
        "rouge1_ours": statistics.fmean(rouge1_ours) if rouge1_ours else 0.0,
        "rouge1_delta": statistics.fmean([b - o for b, o in zip(rouge1_baseline, rouge1_ours)]) if rouge1_baseline else 0.0,
        "rouge2_baseline": statistics.fmean(rouge2_baseline) if rouge2_baseline else 0.0,
        "rouge2_ours": statistics.fmean(rouge2_ours) if rouge2_ours else 0.0,
        "rouge2_delta": statistics.fmean([b - o for b, o in zip(rouge2_baseline, rouge2_ours)]) if rouge2_baseline else 0.0,
        "rougel_baseline": statistics.fmean(rougel_baseline) if rougel_baseline else 0.0,
        "rougel_ours": statistics.fmean(rougel_ours) if rougel_ours else 0.0,
        "rougel_delta": statistics.fmean([b - o for b, o in zip(rougel_baseline, rougel_ours)]) if rougel_baseline else 0.0,
        "prededup_saved_mean": statistics.fmean([float(r.get("dedup_saved_candidates", 0)) for r in per_prompt_rows]),
        "prededup_saved_ratio": prededup_removed_total / total_candidates if total_candidates > 0 else 0.0,
        "tree_pruned_ratio_total": tree_pruned_total / total_candidates if total_candidates > 0 else 0.0,
        "tree_pruned_ratio_post_dedup": tree_pruned_total / prededup_kept_total if prededup_kept_total > 0 else 0.0,
        "prededup_unique_keys_mean": statistics.fmean(unique_vals) if unique_vals else 0.0,
        "prededup_max_group_mean": statistics.fmean(group_vals) if group_vals else 0.0,
        "rm_calls_fallback": int(sum(int(r.get("rm_calls_fallback_prompt", 0)) for r in per_prompt_rows)),
        "rm_calls_non_fallback": int(sum(int(r.get("rm_calls_non_fallback_prompt", 0)) for r in per_prompt_rows)),
    }


def summarize_general_run(per_prompt_rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    combined = _summarize_general_rows(per_prompt_rows)
    train_rows = [row for row in per_prompt_rows if row.get("split_role") == "train"]
    test_rows = [row for row in per_prompt_rows if row.get("split_role") == "test"]
    train_summary = _summarize_general_rows(train_rows)
    test_summary = _summarize_general_rows(test_rows)

    for prefix, summary in [("train", train_summary), ("test", test_summary)]:
        for key, value in summary.items():
            combined[f"{prefix}_{key}"] = value

    combined.setdefault("time_core_full_rm_seconds", None)
    combined.setdefault("time_core_ours_e2e_seconds", None)
    return combined
