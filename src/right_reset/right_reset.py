from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .hidden import HFHiddenBackend

POSITION_MODES = {"preserve", "reindex"}


@dataclass(frozen=True)
class RightResetConfig:
    layer: int = -1
    final_norm_hook: bool = False
    reset_window_tokens: int = 24
    reset_skip_first: int = 1
    reset_batch_size: int = 64
    require_full_window: bool = True
    position_mode: str = "preserve"

    def validate(self) -> None:
        if int(self.reset_window_tokens) < 1:
            raise ValueError("reset_window_tokens must be at least 1")
        if int(self.reset_skip_first) < 0:
            raise ValueError("reset_skip_first must be non-negative")
        if int(self.reset_skip_first) >= int(self.reset_window_tokens):
            raise ValueError(
                "reset_skip_first must be smaller than reset_window_tokens"
            )
        if int(self.reset_batch_size) < 1:
            raise ValueError("reset_batch_size must be at least 1")
        if str(self.position_mode) not in POSITION_MODES:
            raise ValueError(f"position_mode must be one of {sorted(POSITION_MODES)}")
        if bool(self.final_norm_hook) and int(self.layer) != -1:
            raise ValueError("layer must be -1 when final_norm_hook is enabled")


@dataclass(frozen=True)
class BoundaryScores:
    reset_similarity: list[float | None]
    right_window_tokens: list[int]
    scored_positions: list[int]

    def __post_init__(self) -> None:
        size = len(self.reset_similarity)
        if len(self.right_window_tokens) != size or len(self.scored_positions) != size:
            raise ValueError("boundary score fields must have equal lengths")

    @property
    def strength(self) -> list[float | None]:
        return self.reset_similarity

    @property
    def valid(self) -> list[bool]:
        return [value is not None for value in self.reset_similarity]


def _one_dimensional_ids(input_ids: torch.Tensor) -> torch.Tensor:
    if input_ids.dim() == 1:
        return input_ids.to(dtype=torch.long)
    if input_ids.dim() == 2 and int(input_ids.size(0)) == 1:
        return input_ids[0].to(dtype=torch.long)
    raise ValueError("input_ids must have shape [tokens] or [1, tokens]")


def _full_hidden_matrix(full_hidden: torch.Tensor, token_count: int) -> torch.Tensor:
    full = full_hidden
    if full.dim() == 3:
        if int(full.size(0)) != 1:
            raise ValueError("full_hidden batch dimension must be 1 if present")
        full = full[0]
    if full.dim() != 2 or int(full.size(0)) != int(token_count):
        raise ValueError("full_hidden must have shape [tokens, hidden_size]")
    full = full.detach().cpu().to(dtype=torch.float32)
    if not bool(torch.isfinite(full).all()):
        raise ValueError("full_hidden contains non-finite values")
    return full


@torch.no_grad()
def right_reset_boundary_strengths(
    *,
    backend: HFHiddenBackend,
    input_ids: torch.Tensor,
    full_hidden: torch.Tensor,
    config: RightResetConfig,
    eligible_boundaries: tuple[bool, ...] | None = None,
) -> BoundaryScores:
    """Score token boundaries by suffix invariance under prefix removal.

    For the boundary after token ``i``, compare the full-context hidden states
    of ``tokens[i+1:i+1+window]`` with the hidden states obtained by running the
    same right-side window without its prefix. Invalid or deliberately excluded
    tail boundaries are represented by ``None`` rather than a numeric score.
    """

    config.validate()
    ids = _one_dimensional_ids(input_ids)
    token_count = int(ids.numel())
    edge_count = max(0, token_count - 1)
    if edge_count <= 0:
        return BoundaryScores(
            reset_similarity=[], right_window_tokens=[], scored_positions=[]
        )
    if eligible_boundaries is not None and len(eligible_boundaries) != edge_count:
        raise ValueError("eligible_boundaries must contain one flag per token edge")

    full = _full_hidden_matrix(full_hidden, token_count)
    window = int(config.reset_window_tokens)
    skip = int(config.reset_skip_first)
    batch_size = int(config.reset_batch_size)

    right_window_tokens = [
        min(window, token_count - (edge + 1)) for edge in range(edge_count)
    ]
    scored_positions = [
        max(0, length - skip)
        if (
            (eligible_boundaries is None or bool(eligible_boundaries[edge]))
            and (not bool(config.require_full_window) or length == window)
        )
        else 0
        for edge, length in enumerate(right_window_tokens)
    ]
    scores: list[float | None] = [None] * edge_count
    edges = [edge for edge, count in enumerate(scored_positions) if count > 0]

    for batch_start in range(0, len(edges), batch_size):
        batch_edges = edges[batch_start : batch_start + batch_size]
        spans = [
            (edge + 1, min(token_count, edge + 1 + window)) for edge in batch_edges
        ]
        lengths = [right_end - right_start for right_start, right_end in spans]
        max_len = max(lengths)

        batch_ids = torch.full(
            (len(batch_edges), max_len),
            int(backend.pad_token_id),
            device=backend.device,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (len(batch_edges), max_len), device=backend.device, dtype=torch.long
        )
        position_ids = None
        if str(config.position_mode) == "preserve":
            position_ids = torch.zeros(
                (len(batch_edges), max_len), device=backend.device, dtype=torch.long
            )

        for row, (right_start, right_end) in enumerate(spans):
            length = right_end - right_start
            batch_ids[row, :length] = ids[right_start:right_end].to(
                device=backend.device
            )
            attention_mask[row, :length] = 1
            if position_ids is not None:
                position_ids[row, :length] = torch.arange(
                    right_start,
                    right_end,
                    device=backend.device,
                    dtype=torch.long,
                )

        reset_batch = backend.hidden_for_ids(
            batch_ids,
            layer=int(config.layer),
            final_norm_hook=bool(config.final_norm_hook),
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        if reset_batch.dim() != 3:
            raise ValueError(
                "reset hidden states must have shape [batch, tokens, hidden_size]"
            )
        if tuple(reset_batch.shape[:2]) != (len(batch_edges), max_len):
            raise ValueError("reset hidden-state shape does not match the reset batch")
        if int(reset_batch.size(-1)) != int(full.size(-1)):
            raise ValueError("full and reset hidden sizes differ")

        reset_batch = reset_batch.detach().cpu().to(dtype=torch.float32)
        full_batch = torch.zeros_like(reset_batch)
        valid_mask = torch.zeros((len(batch_edges), max_len), dtype=torch.bool)
        for row, (right_start, right_end) in enumerate(spans):
            length = right_end - right_start
            full_batch[row, :length] = full[right_start:right_end]
            valid_mask[row, skip:length] = True

        valid_hidden = reset_batch[valid_mask]
        if not bool(torch.isfinite(valid_hidden).all()):
            raise ValueError("reset hidden states contain non-finite values")

        full_norm = F.normalize(full_batch, dim=-1, eps=1.0e-6)
        reset_norm = F.normalize(reset_batch, dim=-1, eps=1.0e-6)
        similarity = (full_norm * reset_norm).sum(dim=-1)
        mask = valid_mask.to(dtype=similarity.dtype)
        batch_scores = (similarity * mask).sum(dim=-1) / mask.sum(dim=-1)
        for edge, value in zip(batch_edges, batch_scores.tolist()):
            scores[edge] = float(value)

    return BoundaryScores(
        reset_similarity=scores,
        right_window_tokens=right_window_tokens,
        scored_positions=scored_positions,
    )
