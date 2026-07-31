"""Shared model, tokenizer, and embedding utilities for paper experiments."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from right_reset.hidden import HFHiddenBackend

CHUNKER_MODEL = "Qwen/Qwen3-4B-Base"
CHUNKER_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
BGE_MODEL = "BAAI/bge-base-en-v1.5"
BGE_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_offsets(
    tokenizer: Any, text: str
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(offsets) != int(ids.numel()) or any(end < start for start, end in offsets):
        raise ValueError("invalid tokenizer offsets")
    return ids, offsets


def nearest_edge(offsets: Sequence[tuple[int, int]], position: int) -> int | None:
    if len(offsets) < 2:
        return None
    best: tuple[int, int] | None = None
    for edge in range(len(offsets) - 1):
        boundary = int(offsets[edge + 1][0])
        candidate = (abs(boundary - int(position)), edge)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else int(best[1])


@torch.no_grad()
def full_observables(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    *,
    layer: int,
    lm_head_batch: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    model_ids = ids.to(backend.device).unsqueeze(0)
    output = backend.hidden_model(
        input_ids=model_ids,
        output_hidden_states=True,
        use_cache=False,
    )
    states = tuple(output.hidden_states)
    full_hidden = states[int(layer)][0].detach().cpu().float()
    final_hidden = output.last_hidden_state[0]
    lm_head = backend.model.get_output_embeddings()
    losses = []
    for start in range(0, int(ids.numel()) - 1, int(lm_head_batch)):
        end = min(int(ids.numel()) - 1, start + int(lm_head_batch))
        logits = lm_head(final_hidden[start:end]).float()
        targets = ids[start + 1 : end + 1].to(backend.device)
        losses.append(F.cross_entropy(logits, targets, reduction="none").detach().cpu())
        del logits
    full_nll = torch.cat(losses).float()
    del output, states, final_hidden, model_ids
    return full_hidden, full_nll


@torch.no_grad()
def reset_nll_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    full_nll: torch.Tensor,
    *,
    window: int,
    skip: int,
    batch_size: int,
) -> dict[int, float]:
    output: dict[int, float] = {}
    for batch_start in range(0, len(edges), int(batch_size)):
        batch_edges = list(edges[batch_start : batch_start + int(batch_size)])
        reset_ids = torch.stack(
            [ids[edge + 1 : edge + 1 + window] for edge in batch_edges]
        ).to(backend.device)
        positions = torch.stack(
            [torch.arange(edge + 1, edge + 1 + window) for edge in batch_edges]
        ).to(backend.device)
        logits = backend.model(
            input_ids=reset_ids,
            position_ids=positions,
            use_cache=False,
        ).logits
        targets = reset_ids[:, skip + 1 : window]
        losses = (
            F.cross_entropy(
                logits[:, skip : window - 1].float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            )
            .reshape(len(batch_edges), -1)
            .detach()
            .cpu()
        )
        for row, edge in enumerate(batch_edges):
            start = edge + 1
            reference = full_nll[start + skip : start + window - 1]
            output[int(edge)] = float((losses[row] - reference).mean().item())
        del logits, reset_ids, positions, targets, losses
    return output


def load_embedder(name: str, revision: str, device: str) -> SentenceTransformer:
    model = SentenceTransformer(name, revision=revision, device=device)
    model.max_seq_length = min(int(model.max_seq_length), 512)
    return model


def embed_texts(
    model: SentenceTransformer,
    texts: Sequence[str],
    *,
    query: bool,
    model_name: str,
    batch_size: int,
) -> np.ndarray:
    values = list(texts)
    if query and model_name == BGE_MODEL:
        values = [
            "Represent this sentence for searching relevant passages: " + value
            for value in values
        ]
    encoded = model.encode(
        values,
        batch_size=int(batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(encoded, dtype=np.float32)


def embedding_boundary_scores(
    model: SentenceTransformer,
    ids: torch.Tensor,
    offsets: Sequence[tuple[int, int]],
    text: str,
    edges: Sequence[int],
    *,
    window: int,
    batch_size: int,
) -> dict[int, float]:
    pairs: list[tuple[str, str]] = []
    for edge in edges:
        left_start = max(0, edge + 1 - int(window))
        right_end = min(int(ids.numel()), edge + 1 + int(window))
        left = text[offsets[left_start][0] : offsets[edge][1]]
        right = text[offsets[edge + 1][0] : offsets[right_end - 1][1]]
        pairs.append((left, right))
    flat = [value for pair in pairs for value in pair]
    embeddings = embed_texts(
        model,
        flat,
        query=False,
        model_name=BGE_MODEL,
        batch_size=batch_size,
    )
    return {
        int(edge): float(1.0 - np.dot(embeddings[2 * index], embeddings[2 * index + 1]))
        for index, edge in enumerate(edges)
    }


def resolved_device(value: str) -> str:
    if value != "auto":
        return value
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
