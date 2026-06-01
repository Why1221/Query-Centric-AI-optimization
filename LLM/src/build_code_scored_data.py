# src/build_code_scored_data.py
"""Build MBPP candidate dataset with true RM scores AND correctness labels.

Mirrors build_general_scored_data.py, with code-specific additions:
  * Prompt template includes the first assert from test_list so the model knows
    the required function signature.
  * After RM scoring, each candidate is executed against test_list via
    code_executor.evaluate_response, and `correctness` (bool) + `n_passed` /
    `n_total` are attached to the response dict.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from tqdm import tqdm

from code_executor import evaluate_response
from reward_scorer import RewardScorer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_FILE = str(REPO_ROOT / "data" / "benchmarks" / "code_mbpp_full.json")
DEFAULT_OUTPUT_FILE = str(REPO_ROOT / "results" / "qwen3_8b" / "code" / "data" / "code_mbpp_scored.json")
DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_RM_MODEL = "OpenAssistant/reward-model-deberta-v3-large-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MBPP candidate dataset with RM scores + correctness")
    parser.add_argument("--input-file", type=str, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", type=str, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--generator-model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--rm-model", type=str, default=DEFAULT_RM_MODEL)
    parser.add_argument("--max-prompts", type=int, default=0, help="0 = all items")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--exec-timeout", type=float, default=3.0)
    parser.add_argument("--force-rescore", type=int, default=0, choices=[0, 1])
    parser.add_argument("--generator-dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--rm-dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    return parser.parse_args()


def load_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input file must be a JSON list")
    return data


def build_code_prompt(item: Dict[str, Any]) -> str:
    """Render a code-generation item into a chat prompt.

    Branches on dataset id:
      * humanevalplus_* → HumanEval+ style (complete the given function signature)
      * everything else → MBPP style (task description + first few asserts as hints)
    """
    item_id = str(item.get("id", ""))

    if item_id.startswith("humanevalplus_"):
        signature = item.get("prompt", "").rstrip()
        return (
            f"You are an expert Python programmer. Complete the following Python function. "
            f"The signature and docstring are provided; write the full function body "
            f"(include the def line and any necessary imports).\n\n"
            f"```python\n{signature}\n```\n\n"
            f"Return only the complete function definition inside a ```python``` code block. "
            f"Do not include any explanation outside the code block."
        )

    description = item.get("prompt", "").strip()
    test_list = item.get("test_list", []) or []
    hints = item.get("prompt_hints")
    if hints is None:
        hints = "\n".join(test_list[:3])
    return (
        f"You are an expert Python programmer. Write a Python function to solve the following task.\n\n"
        f"Task:\n{description}\n\n"
        f"Your function must pass these tests:\n{hints}\n\n"
        f"Return only the function definition inside a ```python``` code block. "
        f"Do not include any explanation outside the code block."
    )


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
        and all(
            isinstance(r, dict) and "rm_score" in r and "correctness" in r
            for r in responses
        )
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
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()

    prompts: List[str] = []
    for item in items:
        user_text = build_code_prompt(item)
        messages = [{"role": "user", "content": user_text}]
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


def build_scored_item(
    item: Dict[str, Any],
    responses: Sequence[str],
    scorer: RewardScorer,
    exec_timeout: float,
) -> Dict[str, Any]:
    # RM scoring uses the raw rendered prompt to match what the model saw.
    rm_prompt = build_code_prompt(item)
    rm_scores = scorer.score_batch(rm_prompt, list(responses))

    test_list = item.get("test_list", []) or []
    scored_responses: List[Dict[str, Any]] = []
    for text, score in zip(responses, rm_scores):
        result = evaluate_response(text, test_list, timeout=exec_timeout)
        scored_responses.append(
            {
                "text": text,
                "rm_score": float(score),
                "correctness": bool(result["passed"]),
                "n_passed": int(result["n_passed"]),
                "n_total": int(result["n_total"]),
                "exec_error": result.get("error"),
                "exec_timeout": bool(result.get("timeout", False)),
            }
        )

    out = {
        "id": item.get("id"),
        "task": item.get("task", "code"),
        "prompt": item["prompt"],
        "test_list": list(test_list),
        "responses": scored_responses,
    }
    if "reference" in item:
        out["reference"] = item["reference"]
    return out


def main() -> None:
    args = parse_args()
    items = load_items(args.input_file)
    if args.max_prompts > 0:
        items = items[: args.max_prompts]

    print(f">>> [Code] Building scored dataset from {args.input_file}")
    print(f"    Output: {args.output_file}")
    print(f"    Prompts: {len(items)}")
    print(f"    Generator: {args.generator_model_id} (tp={args.tensor_parallel_size})")
    print(f"    RM model: {args.rm_model}")
    print(f"    Exec timeout: {args.exec_timeout}s")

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

        del llm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(">>> Generator released, loading RM for scoring ...")

    # --- Phase 3: RM scoring + correctness execution ---
    scorer = RewardScorer(model_name=args.rm_model, rm_dtype=args.rm_dtype)
    scored_items: List[Dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]

    for i in reusable_indices:
        scored_items[i] = items[i]

    score_indices = needs_generation_indices + needs_rescore_indices
    for i in tqdm(score_indices, desc="RM+Exec", dynamic_ncols=True):
        if i in generated_responses:
            responses = generated_responses[i]
        else:
            responses = get_existing_candidate_texts(items[i])
        scored_items[i] = build_scored_item(items[i], responses, scorer, args.exec_timeout)

    # --- Phase 4: save ---
    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(scored_items, f, ensure_ascii=False, indent=2)

    # --- quick stats ---
    n_cand = 0
    n_correct = 0
    rm_scores: List[float] = []
    for it in scored_items:
        for r in it.get("responses", []):
            n_cand += 1
            if r.get("correctness"):
                n_correct += 1
            if "rm_score" in r:
                rm_scores.append(float(r["rm_score"]))
    pass_rate = n_correct / n_cand if n_cand else 0.0

    metadata = {
        "task": "code",
        "dataset": "mbpp",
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
        "exec_timeout": float(args.exec_timeout),
        "n_prompts": len(scored_items),
        "n_candidates": n_cand,
        "candidate_pass_rate": pass_rate,
        "rm_score_mean": (sum(rm_scores) / len(rm_scores)) if rm_scores else None,
    }
    meta_path = Path(args.output_file).with_suffix(Path(args.output_file).suffix + ".meta.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f">>> Saved scored dataset to {args.output_file} ({len(scored_items)} items)")
    print(f">>> Candidate pass rate: {n_correct}/{n_cand} = {pass_rate:.4f}")
    print(f">>> Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
