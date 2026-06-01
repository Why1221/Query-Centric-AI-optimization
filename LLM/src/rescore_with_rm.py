"""Rescore (prompt, response) pairs in scored_n32.json files with a new RM,
overwriting the `rm_score` field. Loads RM once, processes all input files.

Usage:
    python src/rescore_with_rm.py \
        --rm-model Skywork/Skywork-Reward-V2-Qwen3-1.7B \
        --inputs results/qwen3_8b_nothink/math/data/gsm8k_scored_n32.json \
                 results/llama31_8b/math/data/gsm8k_scored_n32.json \
                 results/mistral7b_v03/math/data/gsm8k_scored_n32.json \
        --batch-size 16

Each input is rewritten in place (a .bak copy is made first), and meta json gets
`rm_model` updated.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def format_pair(prompt: str, response: str, tokenizer) -> str:
    conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    s = tokenizer.apply_chat_template(conv, tokenize=False)
    if tokenizer.bos_token and s.startswith(tokenizer.bos_token):
        s = s[len(tokenizer.bos_token):]
    return s


def score_batch(rm, tokenizer, device, formatted: List[str], max_length: int = 2048) -> List[float]:
    enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        out = rm(**enc).logits.squeeze(-1).float().cpu().numpy().tolist()
    return out


def rescore_file(path: Path, rm, tokenizer, device, batch_size: int, max_length: int):
    with open(path) as f:
        data = json.load(f)
    n_prompts = len(data)
    n_cand = sum(len(p["responses"]) for p in data)
    print(f"  [{path.name}] {n_prompts} prompts × ~{n_cand // max(1,n_prompts)} candidates = {n_cand} pairs")
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():
        shutil.copy(path, bak)
        print(f"    backed up to {bak.name}")

    # Build flat list of (prompt_idx, cand_idx, formatted_str)
    flat = []
    for pi, p in enumerate(data):
        for ci, r in enumerate(p["responses"]):
            flat.append((pi, ci, format_pair(p["prompt"], r["text"], tokenizer)))

    t0 = time.time()
    scores = []
    for i in range(0, len(flat), batch_size):
        chunk = flat[i:i + batch_size]
        s = score_batch(rm, tokenizer, device, [x[2] for x in chunk], max_length)
        scores.extend(s)
        if (i // batch_size) % 50 == 0 and i > 0:
            done = i + len(chunk)
            print(f"    scored {done}/{len(flat)}  ({time.time()-t0:.0f}s, {done/(time.time()-t0):.0f} pairs/s)")

    # Write back
    for (pi, ci, _), sc in zip(flat, scores):
        data[pi]["responses"][ci]["rm_score"] = float(sc)

    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"    rewrote {path.name} in {time.time()-t0:.0f}s")

    # Update meta
    meta = path.with_suffix(path.suffix + ".meta.json")
    if meta.exists():
        try:
            with open(meta) as f:
                m = json.load(f)
            m["rm_model"] = (rm.config._name_or_path if hasattr(rm.config, "_name_or_path") else None)
            m["skip_rm"] = False
            m["rescored_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(meta, "w") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            print(f"    updated meta {meta.name}")
        except Exception as e:
            print(f"    [warn] failed to update meta: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm-model", required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="one or more *_scored_n32.json paths")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-flash-attn", action="store_true")
    args = ap.parse_args()

    print(f"[rescore] rm_model={args.rm_model}")
    print(f"[rescore] {len(args.inputs)} input file(s)")
    t0 = time.time()

    print("  loading RM ...")
    tokenizer = AutoTokenizer.from_pretrained(args.rm_model, trust_remote_code=True)
    kwargs = dict(torch_dtype=torch.bfloat16, device_map=args.device, num_labels=1, trust_remote_code=True)
    if not args.no_flash_attn:
        try:
            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:
            pass
    rm = AutoModelForSequenceClassification.from_pretrained(args.rm_model, **kwargs)
    rm.eval()
    print(f"  RM loaded in {time.time()-t0:.0f}s")

    for inp in args.inputs:
        rescore_file(Path(inp), rm, tokenizer, args.device, args.batch_size, args.max_length)
    print(f"[rescore] all done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
