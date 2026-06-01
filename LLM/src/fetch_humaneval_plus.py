"""Fetch HumanEval+ from HuggingFace and convert to AdaptiveLayer code format.

Output format mirrors fetch_mbpp.py so the same downstream builder can score it:
    {task, id, prompt, reference, test_list, entry_point, prompt_hints}

HumanEval+ test harnesses contain multi-line helper defs and a `check(candidate)`
call. We wrap the entire harness in a single exec(...) call so the existing
code_executor (which expects each test_list entry to be a single try/except
statement) can run it unchanged.

Saves to data/benchmarks/code_humaneval_plus.json by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = str(REPO_ROOT / "data" / "benchmarks" / "code_humaneval_plus.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch HumanEval+ from HuggingFace")
    p.add_argument("--output-file", type=str, default=DEFAULT_OUTPUT)
    p.add_argument("--dataset-name", type=str, default="evalplus/humanevalplus")
    p.add_argument("--split", type=str, default="test")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from datasets import load_dataset

    print(f">>> Loading {args.dataset_name} split={args.split}")
    ds = load_dataset(args.dataset_name, split=args.split)

    merged = []
    for row in ds:
        task_id = row["task_id"]  # e.g. "HumanEval/0"
        safe_id = task_id.replace("/", "_")
        entry_point = row["entry_point"]
        prompt = row["prompt"]
        canonical = row["canonical_solution"]
        test_code = row["test"]

        harness = f"{test_code}\ncheck({entry_point})\n"
        test_list = [f"exec({harness!r})"]

        merged.append(
            {
                "task": "code",
                "id": f"humanevalplus_{safe_id}",
                "prompt": prompt,
                "reference": canonical,
                "test_list": test_list,
                "entry_point": entry_point,
                "prompt_hints": "",
            }
        )

    merged.sort(key=lambda x: x["id"])
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">>> Saved {len(merged)} items to {out_path}")


if __name__ == "__main__":
    main()
