"""Fetch MBPP (sanitized) from HuggingFace and convert to AdaptiveLayer format.

Output format: list of {task, id, prompt, reference, test_list}
Saves to data/benchmarks/code_mbpp_full.json by default.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = str(REPO_ROOT / "data" / "benchmarks" / "code_mbpp_full.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch MBPP sanitized from HuggingFace")
    parser.add_argument("--output-file", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--splits",
        type=str,
        default="train,validation,test,prompt",
        help="Comma-separated HF splits to merge. Default covers all 974 sanitized items.",
    )
    parser.add_argument("--dataset-name", type=str, default="google-research-datasets/mbpp")
    parser.add_argument("--subset", type=str, default="sanitized")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from datasets import load_dataset

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    print(f">>> Loading {args.dataset_name} ({args.subset}) splits={splits}")

    merged = []
    seen_ids = set()
    for split in splits:
        ds = load_dataset(args.dataset_name, args.subset, split=split)
        for row in ds:
            task_id = row.get("task_id")
            if task_id is None or task_id in seen_ids:
                continue
            seen_ids.add(task_id)
            prompt_text = row.get("prompt") or row.get("text")
            reference = row.get("code", "")
            test_list = row.get("test_list", []) or []
            merged.append(
                {
                    "task": "code",
                    "id": f"mbpp_{task_id}",
                    "prompt": prompt_text,
                    "reference": reference,
                    "test_list": list(test_list),
                }
            )

    merged.sort(key=lambda x: int(x["id"].split("_")[-1]))

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f">>> Saved {len(merged)} items to {out_path}")


if __name__ == "__main__":
    main()
