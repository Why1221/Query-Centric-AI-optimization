from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


_NUM_RE = re.compile(r"[-+]?\d*\.\d+|[-+]?\d+")
_ANSWER_IS_RE = re.compile(r"answer is\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")


def _parse_last_number(fragment: str) -> Optional[float]:
    if not fragment:
        return None
    clean = fragment.replace(",", "")
    numbers = _NUM_RE.findall(clean)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None


def parse_numeric_answer(text: str) -> Tuple[Optional[float], bool]:
    """
    Returns:
      value, parse_failed
    """
    if not text:
        return None, True

    # 1) Official GSM8K marker
    if "####" in text:
        val = _parse_last_number(text.split("####")[-1].strip())
        if val is not None:
            return val, False

    # 2) Common explicit phrasing
    m = _ANSWER_IS_RE.search(text)
    if m:
        val = _parse_last_number(m.group(1))
        if val is not None:
            return val, False

    # 3) LaTeX boxed answer
    boxed = _BOXED_RE.findall(text)
    if boxed:
        val = _parse_last_number(boxed[-1])
        if val is not None:
            return val, False

    # 4) Fallback to last number in whole text
    val = _parse_last_number(text)
    if val is not None:
        return val, False

    return None, True


def compute_candidate_correctness(
    answer_text: str,
    gold_answer_text: str,
    tol: float = 1e-3,
) -> Tuple[int, bool]:
    """
    Returns:
      correctness_01, parse_failed
    """
    gold_val, gold_failed = parse_numeric_answer(gold_answer_text)
    pred_val, pred_failed = parse_numeric_answer(answer_text)
    parse_failed = gold_failed or pred_failed
    if parse_failed or gold_val is None or pred_val is None:
        return 0, True
    return (1 if abs(pred_val - gold_val) <= tol else 0), False


def math_answer_passes_sanity_check(answer_text: str) -> Tuple[bool, str]:
    """
    A lightweight post-RM sanity check for math answers.

    This is intentionally conservative and hand-written:
    - reject obviously truncated endings
    - reject unbalanced braces/parentheses
    - reject unfinished markdown code fences

    If all candidates fail these rules, caller should fall back to the
    original full-RM ranking instead of forcing an empty candidate pool.
    """
    if not answer_text or len(answer_text.strip()) < 10:
        return False, "too_short"

    stripped = answer_text.strip()
    if stripped.count("```") % 2 != 0:
        return False, "unfinished_code_fence"

    last_char = stripped[-1]
    ends_cleanly = last_char in {".", "!", "?", '"', "'", "}", "]", ")", "`"} or last_char.isdigit()

    unbalanced_reason = None
    for open_ch, close_ch in [("(", ")"), ("[", "]"), ("{", "}")]:
        if stripped.count(open_ch) != stripped.count(close_ch):
            unbalanced_reason = f"unbalanced_{open_ch}{close_ch}"
            break

    if unbalanced_reason is None and stripped.count("$") % 2 != 0:
        unbalanced_reason = "unbalanced_dollar"

    # Keep this fix narrow: only reject answers that both end badly and look
    # structurally cut off. That avoids suppressing many otherwise-usable
    # free-form answers while still catching obvious truncation.
    if (not ends_cleanly) and (unbalanced_reason is not None):
        return False, f"bad_ending+{unbalanced_reason}"

    return True, "pass"


def math_shared_filter_passes(answer_text: str, mode: str = "none") -> Tuple[bool, str]:
    """
    A weak candidate-level shared filter applied before both baseline and ours.

    This is deliberately limited to format checks so it behaves like a realistic
    rule-based prefilter rather than a learned selector.
    """
    stripped = (answer_text or "").strip()
    if mode == "none":
        return True, "pass"
    if not stripped:
        return False, "empty"

    if mode == "code_fence":
        return (stripped.count("```") % 2 == 0), "unfinished_code_fence"

    paren_balanced = stripped.count("(") == stripped.count(")")
    brace_balanced = stripped.count("{") == stripped.count("}")
    bracket_balanced = stripped.count("[") == stripped.count("]")
    code_balanced = stripped.count("```") % 2 == 0
    dollar_balanced = stripped.count("$") % 2 == 0

    if mode == "code_or_paren":
        passed = code_balanced and paren_balanced
        reason = "pass" if passed else ("unfinished_code_fence" if not code_balanced else "unbalanced_()")
        return passed, reason

    if mode == "braces_only":
        passed = paren_balanced and brace_balanced and bracket_balanced
        if passed:
            return True, "pass"
        if not paren_balanced:
            return False, "unbalanced_()"
        if not bracket_balanced:
            return False, "unbalanced_[]"
        return False, "unbalanced_{}"

    if mode == "code_or_dollar":
        passed = code_balanced and dollar_balanced
        reason = "pass" if passed else ("unfinished_code_fence" if not code_balanced else "unbalanced_dollar")
        return passed, reason

    if mode == "explicit_answer":
        low = stripped.lower()
        has_hash = "####" in stripped
        has_phrase = "the answer is" in low
        has_boxed = "\\boxed{" in stripped or "\\boxed " in stripped
        if has_hash or has_phrase or has_boxed:
            return True, "pass"
        return False, "no_explicit_answer_marker"

    raise ValueError(f"Unsupported math shared filter mode: {mode}")


def select_rm_baseline_with_rule_fix(
    answers: Sequence[str],
    rm_scores: Sequence[Optional[float]],
    gate_probs: Sequence[float],
    lengths: Sequence[int],
    selection_objective: str,
    enable_rule_fix: bool,
    rule_mode: str = "topk_consensus",
    consensus_topk: int = 5,
    consensus_min_votes: int = 2,
    require_sanity_for_consensus: bool = True,
) -> Tuple[Optional[int], List[bool], List[str]]:
    """
    Choose the baseline candidate.

    The optional rule fix is intentionally limited to the full-RM baseline.

    Modes:
    - topk_consensus: among RM top-k candidates, prefer a repeated numeric
      final answer; otherwise fall back to the highest-RM sane answer.
    - sanity: only demote an obviously truncated top-1 RM answer.
    """
    n = len(answers)
    valid_mask = [True] * n
    reasons = ["pass"] * n

    candidate_indices = list(range(n))
    ranked = _rank_indices(candidate_indices, rm_scores, gate_probs, lengths)
    if not ranked:
        return None, valid_mask, reasons

    if (not enable_rule_fix) or selection_objective != "rm":
        return ranked[0], valid_mask, reasons

    parsed_values: List[Optional[float]] = [None] * n
    for i, answer in enumerate(answers):
        passed, reason = math_answer_passes_sanity_check(answer)
        valid_mask[i] = bool(passed)
        reasons[i] = str(reason)
        value, failed = parse_numeric_answer(answer)
        if not failed and value is not None:
            parsed_values[i] = float(value)

    if rule_mode == "topk_consensus":
        topk = max(1, min(int(consensus_topk), len(ranked)))
        groups: Dict[float, List[int]] = defaultdict(list)
        for idx in ranked[:topk]:
            value = parsed_values[idx]
            if value is None:
                continue
            if require_sanity_for_consensus and not valid_mask[idx]:
                continue
            groups[float(value)].append(idx)

        eligible_values = [value for value, members in groups.items() if len(members) >= int(consensus_min_votes)]
        if eligible_values:
            best_value = max(
                eligible_values,
                key=lambda value: (
                    len(groups[value]),
                    max(
                        (
                            rm_scores[i]
                            if rm_scores[i] is not None
                            else -math.inf
                        )
                        for i in groups[value]
                    ),
                ),
            )
            best_idx = _rank_indices(groups[best_value], rm_scores, gate_probs, lengths)[0]
            return best_idx, valid_mask, reasons

        sane_ranked = [idx for idx in ranked if valid_mask[idx]]
        if sane_ranked:
            return sane_ranked[0], valid_mask, reasons
        return ranked[0], valid_mask, reasons

    if rule_mode != "sanity":
        raise ValueError(f"Unsupported baseline rule mode: {rule_mode}")

    top_idx = ranked[0]
    if valid_mask[top_idx]:
        return top_idx, valid_mask, reasons

    for idx in ranked[1:]:
        if valid_mask[idx]:
            return idx, valid_mask, reasons

    return top_idx, valid_mask, reasons


def _rank_indices(
    indices: Sequence[int],
    rm_scores: Sequence[Optional[float]],
    gate_probs: Sequence[float],
    lengths: Sequence[int],
) -> List[int]:
    has_any_rm = any(rm_scores[i] is not None for i in indices)

    def key(i: int) -> Tuple[float, float, int, int]:
        rm = rm_scores[i] if rm_scores[i] is not None else -math.inf
        if not has_any_rm:
            rm = -math.inf
        return (rm, float(gate_probs[i]), int(lengths[i]), -int(i))

    return sorted(indices, key=key, reverse=True)


def select_candidate_index(
    candidate_indices: Sequence[int],
    selection_objective: str,
    correctness: Sequence[int],
    rm_scores: Sequence[Optional[float]],
    gate_probs: Sequence[float],
    lengths: Sequence[int],
) -> Optional[int]:
    if not candidate_indices:
        return None

    if selection_objective not in {"correctness", "rm"}:
        raise ValueError(f"Unsupported selection objective: {selection_objective}")

    if selection_objective == "correctness":
        correct_pool = [i for i in candidate_indices if int(correctness[i]) == 1]
        pool = correct_pool if correct_pool else list(candidate_indices)
        ranked = _rank_indices(pool, rm_scores, gate_probs, lengths)
        return ranked[0] if ranked else None

    # RM objective
    ranked = _rank_indices(candidate_indices, rm_scores, gate_probs, lengths)
    return ranked[0] if ranked else None


def apply_gate_policy(
    gate_probs: Sequence[float],
    eligible_mask: Sequence[bool],
    gate_policy: str,
    tau: float,
    topm: int,
    min_survivors: int,
) -> List[bool]:
    n = len(gate_probs)
    if len(eligible_mask) != n:
        raise ValueError("eligible_mask length mismatch")

    keep = [False] * n
    eligible = [i for i in range(n) if eligible_mask[i]]
    ranked = sorted(eligible, key=lambda i: (float(gate_probs[i]), -i), reverse=True)

    if gate_policy == "threshold":
        for i in eligible:
            keep[i] = float(gate_probs[i]) >= float(tau)
        return keep

    if gate_policy == "topm":
        m = max(0, min(int(topm), len(ranked)))
        for i in ranked[:m]:
            keep[i] = True
        return keep

    if gate_policy == "threshold_topm":
        m = max(0, int(topm))
        # Keep eligible candidates that both pass the threshold and rank in top-m.
        topm_set = set(ranked[:m]) if m > 0 else set()
        for i in eligible:
            keep[i] = (i in topm_set) and (float(gate_probs[i]) >= float(tau))
        survivors = sum(1 for i in eligible if keep[i])
        target = max(0, int(min_survivors))
        if survivors < target:
            for i in ranked:
                if not keep[i]:
                    keep[i] = True
                    survivors += 1
                    if survivors >= target:
                        break
        return keep

    raise ValueError(f"Unsupported gate policy: {gate_policy}")



def enforce_min_survivors(
    kept_mask: Sequence[bool],
    eligible_indices: Sequence[int],
    gate_probs: Sequence[float],
    min_survivors: int,
) -> List[bool]:
    keep = list(kept_mask)
    target = max(0, int(min_survivors))
    if target <= 0:
        return keep
    survivors = sum(1 for i in eligible_indices if keep[i])
    if survivors >= target:
        return keep
    ranked = sorted(eligible_indices, key=lambda i: (float(gate_probs[i]), -int(i)), reverse=True)
    for i in ranked:
        if not keep[i]:
            keep[i] = True
            survivors += 1
            if survivors >= target:
                break
    return keep


def select_fallback_indices(
    n: int,
    prededup_kept_indices: Sequence[int],
    gate_probs: Sequence[float],
    fallback_mode: str,
    fallback_topm: int,
) -> List[int]:
    if fallback_mode == "full_scan":
        return list(range(n))
    if fallback_mode == "dedup_scan":
        return sorted(set(int(i) for i in prededup_kept_indices))
    if fallback_mode == "topm":
        ranked = sorted(
            sorted(set(int(i) for i in prededup_kept_indices)),
            key=lambda i: (float(gate_probs[i]), -int(i)),
            reverse=True,
        )
        m = max(0, min(int(fallback_topm), len(ranked)))
        return ranked[:m]
    if fallback_mode == "none":
        return []
    raise ValueError(f"Unsupported fallback mode: {fallback_mode}")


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


def _empty_math_summary() -> Dict[str, float]:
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
        "rm_regret": 0.0,
        "acc_baseline": 0.0,
        "acc_ours": 0.0,
        "acc_delta": 0.0,
        "prompt_recall_correct": 0.0,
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


def _summarize_math_rows(per_prompt_rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    total = len(per_prompt_rows)
    if total == 0:
        return _empty_math_summary()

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
    rm_regrets = [float(r["baseline_choice"]["rm"]) - float(r["ours_choice"]["rm"]) for r in per_prompt_rows]
    acc_baseline = statistics.fmean([float(r["baseline_choice"]["correct"]) for r in per_prompt_rows])
    acc_ours = statistics.fmean([float(r["ours_choice"]["correct"]) for r in per_prompt_rows])
    rouge1_baseline = [float(r.get("baseline_choice", {}).get("rouge1", 0.0)) for r in per_prompt_rows]
    rouge1_ours = [float(r.get("ours_choice", {}).get("rouge1", 0.0)) for r in per_prompt_rows]
    rouge2_baseline = [float(r.get("baseline_choice", {}).get("rouge2", 0.0)) for r in per_prompt_rows]
    rouge2_ours = [float(r.get("ours_choice", {}).get("rouge2", 0.0)) for r in per_prompt_rows]
    rougel_baseline = [float(r.get("baseline_choice", {}).get("rougel", 0.0)) for r in per_prompt_rows]
    rougel_ours = [float(r.get("ours_choice", {}).get("rougel", 0.0)) for r in per_prompt_rows]

    recall_den = sum(1 for r in per_prompt_rows if r.get("baseline_has_any_correct"))
    recall_num = sum(1 for r in per_prompt_rows if r.get("baseline_has_any_correct") and r["ours_choice"]["correct"] == 1)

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
        "rm_regret": statistics.fmean(rm_regrets) if rm_regrets else 0.0,
        "acc_baseline": acc_baseline,
        "acc_ours": acc_ours,
        "acc_delta": acc_baseline - acc_ours,
        "prompt_recall_correct": (recall_num / recall_den) if recall_den > 0 else 0.0,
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


def summarize_run(per_prompt_rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    combined = _summarize_math_rows(per_prompt_rows)
    train_rows = [row for row in per_prompt_rows if row.get("split_role") == "train"]
    test_rows = [row for row in per_prompt_rows if row.get("split_role") == "test"]
    train_summary = _summarize_math_rows(train_rows)
    test_summary = _summarize_math_rows(test_rows)

    shared_filter_candidates_total = int(sum(int(r.get("original_N", r.get("N", 0))) for r in per_prompt_rows))
    shared_filter_candidates_kept = int(
        sum(sum(1 for keep in r.get("shared_rule_filter_keep_mask", []) if keep) for r in per_prompt_rows)
    )
    combined["shared_rule_filter_candidates_total"] = shared_filter_candidates_total
    combined["shared_rule_filter_candidates_kept"] = shared_filter_candidates_kept
    combined["shared_rule_filter_candidates_removed"] = int(max(0, shared_filter_candidates_total - shared_filter_candidates_kept))
    combined["shared_rule_filter_candidates_kept_ratio"] = (
        shared_filter_candidates_kept / shared_filter_candidates_total if shared_filter_candidates_total > 0 else 0.0
    )

    for prefix, summary in [("train", train_summary), ("test", test_summary)]:
        for key, value in summary.items():
            combined[f"{prefix}_{key}"] = value

    combined.setdefault("time_core_full_rm_seconds", None)
    combined.setdefault("time_core_ours_e2e_seconds", None)
    return combined
