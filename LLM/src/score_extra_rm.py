"""Score existing candidate data with an additional reward model.

Reads an already-scored JSON file (produced by build_general_scored_data.py),
runs every (prompt, response) pair through a new RM, and writes the scores
into a new field on each response dict.  The original rm_score is untouched.

Usage:
    python src/score_extra_rm.py \
        --input  results/qwen3_8b/general/data/general_ultrafeedback_scored.json \
        --output results/qwen3_8b/general/data/general_ultrafeedback_scored_ultraRM.json \
        --rm-model openbmb/UltraRM-13b \
        --score-key ultraRM_score \
        --batch-size 4 \
        --rm-dtype bfloat16

Resume support: if --output already exists and --force-rescore is not set,
prompts whose responses already carry the target score-key are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_scorer import DTYPE_MAP, resolve_requested_dtype


# ── UltraRM-13b custom architecture ────────────────────────────────────────────
# openbmb/UltraRM-13b declares arch="LlamaRewardModel" which = LlamaModel +
# Linear(hidden_size, 1, bias=False) named `regression_head`, scoring the last
# non-pad token's hidden state.

class UltraRewardModel(nn.Module):
    def __init__(self, base_model: nn.Module, hidden_size: int):
        super().__init__()
        self.model = base_model
        self.regression_head = nn.Linear(hidden_size, 1, bias=False)

    @torch.no_grad()
    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # (B, T, H)
        rewards = self.regression_head(hidden).squeeze(-1)  # (B, T)
        # Last non-pad position per row (==  sum(attention_mask)-1 )
        last_idx = attention_mask.sum(dim=1) - 1
        return rewards.gather(1, last_idx.unsqueeze(1)).squeeze(1)  # (B,)


def _build_ultrarm(model_name: str, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    base = AutoModel.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    wrapped = UltraRewardModel(base, config.hidden_size).to(base.device).to(dtype)

    # Load regression_head weight from checkpoint
    import safetensors.torch as st
    from huggingface_hub import snapshot_download
    import glob, os
    snap = snapshot_download(model_name, allow_patterns=["*.bin", "*.safetensors", "*.index.json", "*.json"])
    head_weight = None
    # Try safetensors first, then pytorch bin
    for pattern, loader in [("*.safetensors", st.load_file),
                            ("*.bin", lambda p: torch.load(p, map_location="cpu", weights_only=True))]:
        for fp in sorted(glob.glob(os.path.join(snap, pattern))):
            sd = loader(fp)
            if "regression_head.weight" in sd:
                head_weight = sd["regression_head.weight"]
                break
        if head_weight is not None:
            break
    if head_weight is None:
        raise RuntimeError("regression_head.weight not found in UltraRM checkpoint")
    wrapped.regression_head.weight.data.copy_(head_weight.to(dtype).to(base.device))
    wrapped.eval()
    return wrapped


def _build_seq_cls_model(model_name: str, dtype: torch.dtype):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=dtype,
        num_labels=1,
        trust_remote_code=True,
    )
    model.eval()
    return model


def detect_model_type(model_name: str) -> str:
    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    arch = " ".join(getattr(cfg, "architectures", []) or []).lower()
    if "llamarewardmodel" in arch or "ultrarm" in model_name.lower():
        return "ultrarm"
    if "sequenceclassification" in arch or "rewardmodel" in arch:
        return "seq_cls"
    return "seq_cls"  # default fallback


# ── Input formatting ───────────────────────────────────────────────────────────

def format_input(
    prompt: str,
    response: str,
    tokenizer,
    model_name: str,
) -> str:
    # UltraRM-13b uses this exact template
    if "ultraRM" in model_name or "UltraRM" in model_name:
        return f"Human: {prompt}\n\nAssistant: {response}"
    # Use HF chat template if available
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            pass
    # Generic fallback
    return f"{prompt}\n\n{response}"


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_batch_seq_cls(
    texts: List[str],
    model,
    tokenizer,
    device: torch.device,
    max_length: int = 2048,
) -> List[float]:
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits.squeeze(-1).float().cpu()
    return logits.tolist() if logits.dim() > 0 else [logits.item()]


def score_batch_ultrarm(
    texts: List[str],
    model,
    tokenizer,
    device: torch.device,
    max_length: int = 2048,
) -> List[float]:
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.no_grad():
        rewards = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    return rewards.float().cpu().tolist()


# ── Data helpers ───────────────────────────────────────────────────────────────

def load_data(path: str) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def already_scored(item: Dict[str, Any], score_key: str) -> bool:
    responses = item.get("responses", [])
    return bool(responses) and all(
        isinstance(r, dict) and score_key in r for r in responses
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score existing candidates with an additional RM")
    p.add_argument("--input", required=True, help="Path to existing scored JSON")
    p.add_argument("--output", required=True, help="Output path (can be same as input to update in-place)")
    p.add_argument("--rm-model", default="openbmb/UltraRM-13b", help="HuggingFace model ID")
    p.add_argument("--score-key", default="ultraRM_score", help="Field name to write into each response")
    p.add_argument("--rm-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--batch-size", type=int, default=4, help="Prompts per batch (candidates flattened per prompt)")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--force-rescore", action="store_true", help="Re-score even if score-key already present")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load (resume from output if it exists)
    if not args.force_rescore and Path(args.output).exists():
        print(f"[resume] loading existing output: {args.output}")
        data = load_data(args.output)
    else:
        data = load_data(args.input)
    print(f"[data] {len(data)} prompts loaded")

    skip = sum(1 for item in data if already_scored(item, args.score_key))
    todo = len(data) - skip
    print(f"[skip] {skip} already have '{args.score_key}', scoring {todo}")

    if todo == 0:
        print("[done] nothing to score")
        return

    # Load model
    dtype, dtype_name = resolve_requested_dtype(args.rm_dtype, "bfloat16")
    print(f"[model] detecting type of {args.rm_model} ...")
    model_type = detect_model_type(args.rm_model)
    print(f"[model] type={model_type}, dtype={dtype_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.rm_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model_type == "ultrarm":
        model = _build_ultrarm(args.rm_model, dtype)
    else:
        model = _build_seq_cls_model(args.rm_model, dtype)

    # Find input device
    device = torch.device("cpu")
    for param in model.parameters():
        if param.device.type != "meta":
            device = param.device
            break

    print(f"[model] loaded, input_device={device}")

    # Score
    items_to_score = [item for item in data if not already_scored(item, args.score_key)]
    for item in tqdm(items_to_score, desc=f"Scoring ({args.score_key})", dynamic_ncols=True):
        prompt = item["prompt"]
        responses = item.get("responses", [])
        texts = [
            format_input(prompt, r.get("text", "") if isinstance(r, dict) else r,
                         tokenizer, args.rm_model)
            for r in responses
        ]

        # Score in sub-batches of args.batch_size
        all_scores: List[float] = []
        for start in range(0, len(texts), args.batch_size):
            chunk = texts[start: start + args.batch_size]
            if model_type == "ultrarm":
                all_scores.extend(score_batch_ultrarm(chunk, model, tokenizer, device, args.max_length))
            else:
                all_scores.extend(score_batch_seq_cls(chunk, model, tokenizer, device, args.max_length))

        for resp, score in zip(responses, all_scores):
            if isinstance(resp, dict):
                resp[args.score_key] = round(float(score), 6)

    # Save
    out_dir = str(Path(args.output).parent)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save metadata
    meta = {
        "source_input": args.input,
        "rm_model": args.rm_model,
        "score_key": args.score_key,
        "rm_dtype": dtype_name,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "prompts_scored": todo,
        "total_prompts": len(data),
    }
    meta_path = Path(args.output).with_suffix(Path(args.output).suffix + f".{args.score_key}.meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    total_candidates = sum(len(item.get("responses", [])) for item in data)
    print(f"\n[done] scored {todo} prompts ({total_candidates} total candidates)")
    print(f"[saved] {args.output}")
    print(f"[meta]  {meta_path}")


if __name__ == "__main__":
    main()
