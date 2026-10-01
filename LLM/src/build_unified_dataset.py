"""Build unified dataset: combine MBPP+HE+ → code.json per model, and convert
all raw scored_n32.json files to a uniform schema:

    [
      {
        "prompt": "...",
        "dataset": "mbpp" | "humaneval_plus" | "gsm8k" | "ultrafeedback",
        "responses": [
          {"text": "...", "accuracy": 0|1|float, "score": float},
          ...
        ]
      },
      ...
    ]

  * "accuracy" = correctness (0/1) for math/code; = ultraRM_score (continuous)
    for general.
  * "score" = rm_score (the operational RM). For general we copy from
    `ultraRM_score` (since UltraRM is the operational RM there).

Run:
    python src/build_unified_dataset.py \
        --models qwen3_8b_nothink llama31_8b mistral7b_v03 qwen3_32b_nothink \
        --out-dir data_unified
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def to_unified_responses(prompt_dict: Dict[str, Any], dataset: str, accuracy_key: str, score_key: str) -> List[Dict[str, Any]]:
    out = []
    for r in prompt_dict["responses"]:
        acc = r.get(accuracy_key)
        sc = r.get(score_key)
        if acc is None and accuracy_key == "correctness":
            acc = 0
        out.append({
            "text": r.get("text", ""),
            "accuracy": float(acc) if acc is not None else None,
            "score": float(sc) if sc is not None else None,
        })
    return out


def build_math(model: str, base: Path, out_dir: Path):
    src = base / f"results/{model}/math/data/gsm8k_scored_n32.json"
    if not src.exists():
        print(f"  [math] {model}: source missing, skip")
        return
    data = json.load(open(src))
    out = []
    for p in data:
        out.append({
            "prompt": p["prompt"],
            "dataset": "gsm8k",
            "responses": to_unified_responses(p, "gsm8k", accuracy_key="correctness", score_key="rm_score"),
        })
    dst = out_dir / model / "math.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    n_score = sum(1 for p in out for r in p["responses"] if r["score"] is not None)
    n_total = sum(len(p["responses"]) for p in out)
    print(f"  [math] {model}: {len(out)} prompts → {dst}  (scores: {n_score}/{n_total})")


def build_code(model: str, base: Path, out_dir: Path):
    out = []
    counts = {}
    for ds_name, fn in [("mbpp", "code_mbpp_scored_n32.json"),
                        ("humaneval_plus", "code_humaneval_plus_scored_n32.json")]:
        src = base / f"results/{model}/code/data/{fn}"
        if not src.exists():
            print(f"  [code] {model}/{ds_name}: missing, skip")
            continue
        data = json.load(open(src))
        for p in data:
            out.append({
                "prompt": p["prompt"],
                "dataset": ds_name,
                "responses": to_unified_responses(p, ds_name, accuracy_key="correctness", score_key="rm_score"),
            })
        counts[ds_name] = len(data)
    dst = out_dir / model / "code.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    n_score = sum(1 for p in out for r in p["responses"] if r["score"] is not None)
    n_total = sum(len(p["responses"]) for p in out)
    parts = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"  [code] {model}: {len(out)} prompts ({parts}) → {dst}  (scores: {n_score}/{n_total})")


def build_general(model: str, base: Path, out_dir: Path):
    src = base / f"results/{model}/general/data/general_ultrafeedback_scored_n32.json"
    if not src.exists():
        print(f"  [general] {model}: source missing, skip")
        return
    data = json.load(open(src))
    out = []
    for p in data:
        # accuracy = ultraRM_score; score (operational RM) = ultraRM_score too
        # (per user: "用 UltraRM, 这个可以接受")
        new_responses = []
        for r in p["responses"]:
            ev = r.get("ultraRM_score")
            new_responses.append({
                "text": r.get("text", ""),
                "accuracy": float(ev) if ev is not None else None,
                "score": float(ev) if ev is not None else None,
            })
        out.append({
            "prompt": p["prompt"],
            "dataset": "ultrafeedback",
            "responses": new_responses,
        })
    dst = out_dir / model / "general.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    n_score = sum(1 for p in out for r in p["responses"] if r["score"] is not None)
    n_total = sum(len(p["responses"]) for p in out)
    print(f"  [general] {model}: {len(out)} prompts → {dst}  (scores: {n_score}/{n_total})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["qwen3_8b_nothink", "llama31_8b", "mistral7b_v03", "qwen3_32b_nothink"])
    ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out-dir", default="data_unified")
    ap.add_argument("--pipelines", nargs="+", default=["math", "code", "general"])
    args = ap.parse_args()

    base = Path(args.base)
    out_dir = base / args.out_dir
    print(f"[unify] base={base}, out_dir={out_dir}")

    builders = {"math": build_math, "code": build_code, "general": build_general}
    for model in args.models:
        print(f"\n=== {model} ===")
        for pipe in args.pipelines:
            builders[pipe](model, base, out_dir)


if __name__ == "__main__":
    main()
