# src/build_general_scored_data.py
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from tqdm import tqdm

from reward_scorer import RewardScorer, resolve_requested_dtype
from score_extra_rm import (
    _build_ultrarm,
    _build_seq_cls_model,
    detect_model_type,
    format_input,
    score_batch_ultrarm,
    score_batch_seq_cls,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_FILE = str(REPO_ROOT / "data" / "benchmarks" / "general_ultrafeedback_test.json")
DEFAULT_OUTPUT_FILE = str(REPO_ROOT / "data" / "general_ultrafeedback_scored.json")
DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_RM_MODEL = "OpenAssistant/reward-model-deberta-v3-large-v2"
DEFAULT_EVAL_RM_MODEL = "openbmb/UltraRM-13b"
DEFAULT_EVAL_SCORE_KEY = "ultraRM_score"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build UltraFeedback candidate dataset with true RM scores")
    parser.add_argument("--input-file", type=str, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", type=str, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--generator-model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--rm-model", type=str, default=DEFAULT_RM_MODEL)
    parser.add_argument("--max-prompts", type=int, default=200)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--force-rescore", type=int, default=0, choices=[0, 1])
    parser.add_argument("--generator-dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--rm-dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="vLLM tensor parallel size (number of GPUs for generation)")
    parser.add_argument("--eval-rm-model", type=str, default=DEFAULT_EVAL_RM_MODEL,
                        help="Independent evaluation RM (used as accuracy metric). Set to '' to skip.")
    parser.add_argument("--eval-score-key", type=str, default=DEFAULT_EVAL_SCORE_KEY,
                        help="Field name to store eval-RM score on each response")
    parser.add_argument("--eval-rm-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-max-length", type=int, default=2048)
    return parser.parse_args()


def load_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input file must be a JSON list")
    return data


def get_existing_candidate_texts(item: Dict[str, Any]) -> List[str]:
    responses = item.get("responses", [])
    if not responses:
        return []
    texts: List[str] = []
    for resp in responses:
        if isinstance(resp, str):
            texts.append(resp)
        elif isinstance(resp, dict) and "text" in resp:
            texts.append(resp["text"])
    return texts


def can_reuse_item(item: Dict[str, Any], force_rescore: bool) -> bool:
    responses = item.get("responses", [])
    if not responses or force_rescore:
        return False
    return (
        isinstance(responses[0], dict)
        and all(isinstance(r, dict) and "rm_score" in r for r in responses)
    )


def build_generator_vllm(model_id: str, dtype_name: str, tensor_parallel_size: int):
    from vllm import LLM

    print(f">>> Loading generator (vLLM): {model_id} dtype={dtype_name} tp={tensor_parallel_size}")
    import os as _os
    llm = LLM(
        model=model_id,
        dtype=dtype_name,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        max_model_len=int(_os.environ.get("VLLM_MAX_MODEL_LEN", "8192")),
    )
    print(f">>> Generator loaded (vLLM)")
    return llm


def generate_all_candidates_vllm(
    llm,
    items: Sequence[Dict[str, Any]],
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> List[List[str]]:
    """Batch-generate candidates for all items via vLLM offline inference.

    Returns a list aligned with *items*: result[i] is a list of response texts
    for items[i].
    """
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()

    prompts: List[str] = []
    for item in items:
        messages = [{"role": "user", "content": item["prompt"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(text)

    params = SamplingParams(
        n=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )

    print(f">>> Generating {len(prompts)} prompts × {num_samples} samples via vLLM ...")
    outputs = llm.generate(prompts, params)

    results: List[List[str]] = []
    for output in outputs:
        results.append([o.text for o in output.outputs])
    return results


def build_scored_item(item: Dict[str, Any], responses: Sequence[str], scorer: RewardScorer) -> Dict[str, Any]:
    rm_scores = scorer.score_batch(item["prompt"], list(responses))
    scored_responses = [
        {"text": text, "rm_score": float(score)}
        for text, score in zip(responses, rm_scores)
    ]
    out = {
        "id": item.get("id"),
        "task": item.get("task", "general"),
        "prompt": item["prompt"],
        "responses": scored_responses,
    }
    if "reference" in item:
        out["reference"] = item["reference"]
    return out


def score_with_eval_rm(
    scored_items: List[Dict[str, Any]],
    indices: Sequence[int],
    model_name: str,
    dtype_name: str,
    score_key: str,
    batch_size: int,
    max_length: int,
) -> None:
    """In-place add `score_key` to each response dict for the given item indices."""
    import torch

    dtype, resolved_name = resolve_requested_dtype(dtype_name, "bfloat16")
    model_type = detect_model_type(model_name)
    print(f">>> [EvalRM] Loading {model_name} type={model_type} dtype={resolved_name}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_type == "ultrarm":
        model = _build_ultrarm(model_name, dtype)
        score_fn = score_batch_ultrarm
    else:
        model = _build_seq_cls_model(model_name, dtype)
        score_fn = score_batch_seq_cls

    device = torch.device("cpu")
    for param in model.parameters():
        if param.device.type != "meta":
            device = param.device
            break
    print(f">>> [EvalRM] loaded, input_device={device}")

    for i in tqdm(indices, desc=f"EvalRM ({score_key})", dynamic_ncols=True):
        item = scored_items[i]
        prompt = item["prompt"]
        responses = item.get("responses", [])
        texts = [
            format_input(prompt, r["text"] if isinstance(r, dict) else r, tokenizer, model_name)
            for r in responses
        ]
        all_scores: List[float] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            all_scores.extend(score_fn(chunk, model, tokenizer, device, max_length))
        for resp, score in zip(responses, all_scores):
            if isinstance(resp, dict):
                resp[score_key] = round(float(score), 6)


def main() -> None:
    args = parse_args()
    items = load_items(args.input_file)
    if args.max_prompts > 0:
        items = items[: args.max_prompts]

    print(f">>> [General] Building scored dataset from {args.input_file}")
    print(f"    Output: {args.output_file}")
    print(f"    Prompts: {len(items)}")
    print(f"    Generator: {args.generator_model_id} (tp={args.tensor_parallel_size})")
    print(f"    RM model: {args.rm_model}")

    # --- Phase 1: classify items ---
    reusable_indices: List[int] = []
    needs_generation_indices: List[int] = []
    needs_rescore_indices: List[int] = []

    for i, item in enumerate(items):
        if can_reuse_item(item, force_rescore=bool(args.force_rescore)):
            reusable_indices.append(i)
        elif get_existing_candidate_texts(item):
            needs_rescore_indices.append(i)
        else:
            needs_generation_indices.append(i)

    print(
        f"    reusable={len(reusable_indices)} "
        f"needs_generation={len(needs_generation_indices)} "
        f"needs_rescore={len(needs_rescore_indices)}"
    )

    # --- Phase 2: vLLM batch generation ---
    generated_responses: Dict[int, List[str]] = {}

    if needs_generation_indices:
        gen_items = [items[i] for i in needs_generation_indices]
        llm = build_generator_vllm(
            args.generator_model_id,
            args.generator_dtype,
            args.tensor_parallel_size,
        )
        gen_results = generate_all_candidates_vllm(
            llm,
            gen_items,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
        )
        for idx, responses in zip(needs_generation_indices, gen_results):
            generated_responses[idx] = responses

        # Free GPU memory before loading RM
        del llm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(">>> Generator released, loading RM for scoring ...")

    # --- Phase 3: RM scoring ---
    scorer = RewardScorer(model_name=args.rm_model, rm_dtype=args.rm_dtype)
    scored_items: List[Dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]

    for i in reusable_indices:
        scored_items[i] = items[i]

    score_indices = needs_generation_indices + needs_rescore_indices
    for i in tqdm(score_indices, desc="RM Scoring", dynamic_ncols=True):
        if i in generated_responses:
            responses = generated_responses[i]
        else:
            responses = get_existing_candidate_texts(items[i])
        scored_items[i] = build_scored_item(items[i], responses, scorer)

    # --- Phase 3.5: independent eval RM scoring (treated as accuracy signal) ---
    if args.eval_rm_model:
        # Release Skywork RM before loading the larger eval RM
        del scorer
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

        # Score items that don't already carry eval-score-key, or all if force_rescore
        def _needs_eval(item: Dict[str, Any]) -> bool:
            resps = item.get("responses", [])
            if not resps:
                return False
            return not all(
                isinstance(r, dict) and args.eval_score_key in r for r in resps
            )

        eval_indices = [
            i for i, item in enumerate(scored_items)
            if bool(args.force_rescore) or _needs_eval(item)
        ]
        print(f">>> [EvalRM] scoring {len(eval_indices)} / {len(scored_items)} prompts")

        if eval_indices:
            score_with_eval_rm(
                scored_items=scored_items,
                indices=eval_indices,
                model_name=args.eval_rm_model,
                dtype_name=args.eval_rm_dtype,
                score_key=args.eval_score_key,
                batch_size=args.eval_batch_size,
                max_length=args.eval_max_length,
            )

    # --- Phase 4: save ---
    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(scored_items, f, ensure_ascii=False, indent=2)

    metadata = {
        "task": "general",
        "dataset": "ultrafeedback",
        "input_file": args.input_file,
        "output_file": args.output_file,
        "generator_model_id": args.generator_model_id,
        "rm_model": args.rm_model,
        "generator_dtype": args.generator_dtype,
        "rm_dtype": args.rm_dtype,
        "tensor_parallel_size": int(args.tensor_parallel_size),
        "max_prompts": int(args.max_prompts),
        "num_samples": int(args.num_samples),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "eval_rm_model": args.eval_rm_model or None,
        "eval_score_key": args.eval_score_key if args.eval_rm_model else None,
        "eval_rm_dtype": args.eval_rm_dtype if args.eval_rm_model else None,
    }
    meta_path = Path(args.output_file).with_suffix(Path(args.output_file).suffix + ".meta.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f">>> Saved scored dataset to {args.output_file} ({len(scored_items)} items)")
    print(f">>> Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
