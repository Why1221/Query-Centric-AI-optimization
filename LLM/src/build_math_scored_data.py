from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from datasets import load_dataset

from math_pipeline_core import compute_candidate_correctness
from reward_scorer import RewardScorer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_FILE = str(REPO_ROOT / "data" / "gsm8k_scored_data.json")
DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_RM_MODEL = "OpenAssistant/reward-model-deberta-v3-large-v2"
SYSTEM_PROMPT = (
    "You are a helpful assistant. Please solve the math problem step by step. "
    "Put your final answer after '####'."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build GSM8K candidate dataset with true RM scores")
    parser.add_argument("--output-file", type=str, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--generator-model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--rm-model", type=str, default=DEFAULT_RM_MODEL)
    parser.add_argument("--dataset-split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--max-prompts", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.80)
    parser.add_argument("--top-p", type=float, default=0.80)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--generator-dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--rm-dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-rm", action="store_true",
                        help="Skip RM scoring (rm_score=None). Use when no suitable math RM is available yet; re-score later with a dedicated script.")
    return parser.parse_args()


def build_generator_vllm(model_id: str, dtype_name: str, tensor_parallel_size: int):
    from vllm import LLM

    print(f">>> Loading math generator (vLLM): {model_id} dtype={dtype_name} tp={tensor_parallel_size}")
    llm = LLM(
        model=model_id,
        dtype=dtype_name,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        max_model_len=int(os.environ.get("VLLM_MAX_MODEL_LEN", "8192")),
    )
    print(">>> Math generator loaded (vLLM)")
    return llm


def generate_all_candidates_vllm(
    llm,
    items: Sequence[Dict[str, Any]],
    num_samples: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> List[List[str]]:
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    prompts: List[str] = []
    for item in items:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))

    params = SamplingParams(
        n=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )
    print(f">>> Generating {len(prompts)} GSM8K prompts × {num_samples} samples via vLLM ...")
    outputs = llm.generate(prompts, params)
    return [[o.text for o in output.outputs] for output in outputs]


def build_scored_item(item: Dict[str, Any], responses: Sequence[str], scorer) -> Dict[str, Any]:
    if scorer is None:
        rm_scores = [None] * len(responses)
    else:
        rm_scores = scorer.score_batch(item["prompt"], list(responses))
    scored_responses = []
    for text, rm_score in zip(responses, rm_scores):
        correctness, parse_failed = compute_candidate_correctness(text, item["gold_answer"])
        scored_responses.append(
            {
                "text": text,
                "rm_score": None if rm_score is None else float(rm_score),
                "correctness": int(correctness),
                "score": float(correctness),
                "parse_failed": bool(parse_failed),
            }
        )
    return {
        "id": item["id"],
        "prompt": item["prompt"],
        "gold_answer": item["gold_answer"],
        "responses": scored_responses,
    }


def load_items(dataset_split: str, max_prompts: int, seed: int) -> List[Dict[str, Any]]:
    ds = load_dataset("gsm8k", "main", split=dataset_split)
    ds = ds.shuffle(seed=seed)
    if max_prompts > 0:
        ds = ds.select(range(max_prompts))
    items: List[Dict[str, Any]] = []
    for idx, item in enumerate(ds):
        items.append(
            {
                "id": item.get("id", idx),
                "prompt": item["question"],
                "gold_answer": item["answer"],
            }
        )
    return items


def main() -> None:
    args = parse_args()
    items = load_items(args.dataset_split, args.max_prompts, args.seed)

    print(f">>> [Math] Building scored dataset from gsm8k/{args.dataset_split}")
    print(f"    Output: {args.output_file}")
    print(f"    Prompts: {len(items)}")
    print(f"    Generator: {args.generator_model_id} (tp={args.tensor_parallel_size})")
    print(f"    RM model: {args.rm_model}")

    llm = build_generator_vllm(
        args.generator_model_id,
        args.generator_dtype,
        args.tensor_parallel_size,
    )
    gen_results = generate_all_candidates_vllm(
        llm,
        items,
        num_samples=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )

    del llm
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    if args.skip_rm:
        print(">>> Math generator released, SKIPPING RM scoring (--skip-rm).")
        scorer = None
    else:
        print(">>> Math generator released, loading RM for scoring ...")
        scorer = RewardScorer(model_name=args.rm_model, rm_dtype=args.rm_dtype)
    scored_items = [build_scored_item(item, responses, scorer) for item, responses in zip(items, gen_results)]

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scored_items, ensure_ascii=False, indent=2), encoding="utf-8")

    metadata = {
        "task": "math",
        "dataset": "gsm8k",
        "dataset_split": args.dataset_split,
        "generator_model_id": args.generator_model_id,
        "rm_model": None if args.skip_rm else args.rm_model,
        "skip_rm": bool(args.skip_rm),
        "generator_dtype": args.generator_dtype,
        "rm_dtype": args.rm_dtype,
        "tensor_parallel_size": int(args.tensor_parallel_size),
        "max_prompts": int(args.max_prompts),
        "num_samples": int(args.num_samples),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "seed": int(args.seed),
        "output_file": str(out_path),
    }
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">>> Saved scored math dataset to {out_path} ({len(scored_items)} items)")
    print(f">>> Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
