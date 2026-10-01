"""Pinned CPU embedding encoders. Download weights separately with prepare_models.py."""
from __future__ import annotations
import sys
import time
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
MINILM_DIR = ROOT / 'models/revision/all-MiniLM-L6-v2'
MODEL_DIR = ROOT / 'models/revision/nomic-embed-text-v1.5'
CODE_DIR = ROOT / 'models/revision/nomic_cpu_code'
CONTEXT = 8192
PREFIX = 'classification: '
def dump(path, value):
    path.write_text(json.dumps(value, indent=2))

class Encoder:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(4)
        start = time.perf_counter()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MINILM_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(MINILM_DIR, local_files_only=True,
            use_safetensors=True, trust_remote_code=False).to('cpu').eval()
        self.load_seconds = time.perf_counter() - start
        assert all(p.device.type == 'cpu' for p in self.model.parameters())

    def encode(self, texts: list[str], tag: str) -> tuple[np.ndarray, dict]:
        start = time.perf_counter()
        # Tokenize without truncation first to audit actual information loss.
        tokens = self.tokenizer(texts, truncation=False, padding=False,
                                verbose=False)['input_ids']
        lengths = np.asarray([len(x) for x in tokens])
        order = np.argsort(lengths, kind='stable')
        result = np.empty((len(texts), 384), dtype=np.float32)
        last_log = time.perf_counter()
        with self.torch.inference_mode():
            for start_row in range(0, len(texts), 32):
                ids = order[start_row:start_row+32]
                # Preserve final SEP token under the model card's 256-token limit.
                batch = [{'input_ids': tokens[i] if len(tokens[i]) <= 256 else
                          tokens[i][:255] + [self.tokenizer.sep_token_id]} for i in ids]
                batch = self.tokenizer.pad(batch, padding=True, return_tensors='pt')
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
                result[ids] = pooled.numpy()
                if time.perf_counter()-last_log >= 25:
                    print(f'{tag}: embedded {start_row+len(ids)}/{len(texts)} unique texts', flush=True)
                    last_log = time.perf_counter()
        return result, dict(cold_feature_seconds=time.perf_counter()-start,
            unique_texts=len(texts), unique_truncated_count=int((lengths > 256).sum()),
            token_lengths=lengths.tolist(), model_load_seconds=self.load_seconds)

def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=False, model_max_length=CONTEXT)


def tokenize_all(tok, texts: list[str]) -> list[list[int]]:
    return tok([PREFIX + t for t in texts], truncation=False, padding=False,
               verbose=False)['input_ids']


def check_lengths(tokens: list[list[int]], limit: int = CONTEXT) -> np.ndarray:
    lengths = np.asarray([len(t) for t in tokens], dtype=np.int64)
    if not len(lengths) or np.any(lengths <= 0):
        raise ValueError('Empty token population')
    if np.any(lengths > limit):
        raise ValueError(f'Full text exceeds context: max={lengths.max()}, limit={limit}; no truncation allowed')
    return lengths


def fulltext_chunks(tokens: list[list[int]], prefix_ids: list[int], limit: int = CONTEXT):
    """Preserve every response token; repeat only prefix/CLS/SEP across chunks."""
    capacity = limit - len(prefix_ids) - 2
    if capacity < 1:
        raise ValueError('Context cannot contain a response token')
    chunks, owners, weights = [], [], []
    for owner, seq in enumerate(tokens):
        if seq[1:1 + len(prefix_ids)] != prefix_ids:
            raise ValueError('Unexpected prefix tokenization')
        body = seq[1 + len(prefix_ids):-1]
        if len(seq) <= limit:
            parts = [body]
        else:
            parts = [body[i:i + capacity] for i in range(0, len(body), capacity)]
        assert sum(map(len, parts)) == len(body)
        for part in parts:
            chunks.append([seq[0]] + prefix_ids + part + [seq[-1]])
            owners.append(owner)
            weights.append(max(1, len(part)))
    return chunks, np.asarray(owners), np.asarray(weights, dtype=np.float64)


def aggregate_chunks(values: np.ndarray, owners: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    result = np.zeros((n, values.shape[1]), dtype=np.float64)
    np.add.at(result, owners, values * weights[:, None])
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    # Preserve exact single-chunk outputs, avoiding gratuitous float round-off.
    counts = np.bincount(owners, minlength=n)
    single = counts[owners] == 1
    result[owners[single]] = values[single]
    return result.astype(np.float32)


def batches(lengths: np.ndarray, max_batch: int = 32, token_budget: int = 8192):
    """Sorted batches; >2048-token rows share exact lengths for dynamic-NTK invariance."""
    order = np.argsort(lengths, kind='stable')
    current: list[int] = []
    for idx in order:
        size = int(lengths[idx])
        if current and (len(current) >= max_batch or (len(current) + 1) * size > token_budget
                        or (size > 2048 and size != int(lengths[current[0]]))):
            yield np.asarray(current, dtype=int)
            current = []
        current.append(int(idx))
    if current:
        yield np.asarray(current, dtype=int)


class FullTextEncoder:
    def __init__(self) -> None:
        import torch
        from safetensors.torch import load_file
        sys.path.insert(0, str(CODE_DIR.parent))
        from nomic_cpu_code.configuration_hf_nomic_bert import NomicBertConfig
        from nomic_cpu_code.modeling_hf_nomic_bert import NomicBertModel
        torch.set_num_threads(4)
        self.torch = torch
        started = time.perf_counter()
        self.tokenizer = tokenizer()
        config = NomicBertConfig.from_pretrained(MODEL_DIR, local_files_only=True)
        config.rotary_scaling_factor = 2.0
        config.use_flash_attn = False
        config.fused_bias_fc = False
        config.fused_dropout_add_ln = False
        self.model = NomicBertModel(config, add_pooling_layer=False)
        # Strict loading avoids the upstream loader's silent missing-weight behavior.
        self.model.load_state_dict(load_file(str(MODEL_DIR / 'model.safetensors')), strict=True)
        self.model.to(device='cpu', dtype=torch.float32).eval()
        self.load_seconds = time.perf_counter() - started
        assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in self.model.parameters())

    def reset_rotary_cache(self) -> None:
        # Upstream dynamic NTK caches can leak a previous long input's scaling into
        # later short inputs. Reset before every encode call; process lengths ascending.
        for layer in self.model.encoder.layers:
            rotary = layer.attn.rotary_emb
            rotary._seq_len_cached = 0
            rotary._cos_cached = rotary._sin_cached = None
            rotary.inv_freq = rotary._compute_inv_freq(device='cpu')

    def encode(self, texts: list[str], tag: str = '', progress_path: Path | None = None) -> tuple[np.ndarray, dict]:
        start = time.perf_counter()
        original = tokenize_all(self.tokenizer, texts)
        original_lengths = np.asarray([len(t) for t in original])
        prefix_ids = self.tokenizer(PREFIX, add_special_tokens=False)['input_ids']
        tokens, owners, weights = fulltext_chunks(original, prefix_ids)
        lengths = check_lengths(tokens)
        tokenize_seconds = time.perf_counter() - start
        self.reset_rotary_cache()
        values = np.empty((len(tokens), 768), dtype=np.float32)
        encoded_tokens = 0
        completed = 0
        last_log = time.perf_counter()
        with self.torch.inference_mode():
            for ids in batches(lengths):
                batch = self.tokenizer.pad([{'input_ids': tokens[i]} for i in ids],
                                          padding=True, return_tensors='pt')
                actual = batch['attention_mask'].sum(1).numpy()
                np.testing.assert_array_equal(actual, lengths[ids])
                output = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(output.dtype)
                pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
                pooled = self.torch.nn.functional.layer_norm(pooled, (768,))
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
                values[ids] = pooled.numpy()
                encoded_tokens += int(actual.sum())
                completed += len(ids)
                if time.perf_counter() - last_log >= 25:
                    progress = dict(tag=tag, completed_chunks=completed, total_chunks=len(tokens),
                                    elapsed_seconds=time.perf_counter()-start,
                                    encoded_tokens=encoded_tokens)
                    print(json.dumps(progress), flush=True)
                    if progress_path:
                        dump(progress_path, progress)
                    last_log = time.perf_counter()
        assert encoded_tokens == int(lengths.sum())
        assert np.isfinite(values).all()
        result = aggregate_chunks(values, owners, weights, len(texts))
        return result, dict(feature_seconds=time.perf_counter()-start,
            tokenize_seconds=tokenize_seconds, unique_texts=len(texts),
            max_tokens=int(original_lengths.max()), mean_tokens=float(original_lengths.mean()),
            chunked_texts=int((original_lengths > CONTEXT).sum()), chunks=len(tokens),
            max_chunk_tokens=int(lengths.max()), original_input_tokens=int(original_lengths.sum()),
            response_tokens=int(sum(len(t)-len(prefix_ids)-2 for t in original)),
            input_tokens=int(lengths.sum()), encoded_tokens=encoded_tokens,
            truncated_texts=0, model_load_seconds=self.load_seconds)
