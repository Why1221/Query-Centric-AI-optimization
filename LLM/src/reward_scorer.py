# src/reward_scorer.py
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_requested_dtype(dtype_name: str | None, default_cuda_dtype: str) -> Tuple[torch.dtype, str]:
    requested = (dtype_name or default_cuda_dtype).lower()
    if requested not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    if not torch.cuda.is_available():
        return torch.float32, "float32"
    return DTYPE_MAP[requested], requested


def resolve_model_input_device(model) -> torch.device:
    try:
        embeddings = model.get_input_embeddings()
        if embeddings is not None and hasattr(embeddings, "weight"):
            device = embeddings.weight.device
            if device.type != "meta":
                return device
    except Exception:
        pass

    for param in model.parameters():
        if param.device.type != "meta":
            return param.device

    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        for location in hf_device_map.values():
            if isinstance(location, int):
                return torch.device(f"cuda:{location}")
            if isinstance(location, str) and location not in {"disk", "meta"}:
                return torch.device(location)

    return torch.device("cpu")


class RewardScorer:
    """
    Wraps a sequence-classification reward model to score (prompt, response) pairs.
    """

    def __init__(
        self,
        model_name: str = "OpenAssistant/reward-model-deberta-v3-large-v2",
        rm_dtype: str = "float16",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        requested_dtype = (rm_dtype or "float16").lower()
        resolved_dtype, resolved_dtype_name = resolve_requested_dtype(requested_dtype, default_cuda_dtype="float16")
        if requested_dtype != resolved_dtype_name:
            print(
                f"[{self.__class__.__name__}] CUDA unavailable; overriding rm_dtype "
                f"{requested_dtype} -> {resolved_dtype_name}"
            )

        print(f"[{self.__class__.__name__}] Loading Reward Model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=resolved_dtype,
            num_labels=1,
        )
        self.model.eval()

        self.model_dtype = resolved_dtype_name
        self.hf_device_map = getattr(self.model, "hf_device_map", None)
        self.input_device = resolve_model_input_device(self.model)
        self.device = str(self.input_device)

        print(
            f"[{self.__class__.__name__}] Model loaded: "
            f"dtype={self.model_dtype}, input_device={self.input_device}, "
            f"hf_device_map_active={self.hf_device_map is not None}"
        )

    def score_batch(self, prompt: str, responses: List[str]) -> List[float]:
        """
        Scores a list of responses for a single prompt.
        Returns: list of scalar scores (higher is better).
        """
        if not responses:
            return []

        inputs = [(prompt, resp) for resp in responses]
        encoded = self.tokenizer(
            inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.input_device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            scores = outputs.logits.squeeze(-1).float().cpu().numpy().tolist()

        return scores

    def score_pairs(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 16) -> List[float]:
        """
        Scores a mixed list of (prompt, response) pairs.
        """
        if not pairs:
            return []

        batch_size = max(1, int(batch_size))
        all_scores: List[float] = []
        for start in range(0, len(pairs), batch_size):
            chunk = list(pairs[start : start + batch_size])
            encoded = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self.input_device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                scores = outputs.logits.squeeze(-1).float().cpu().numpy().tolist()
            all_scores.extend(float(score) for score in scores)

        return all_scores
