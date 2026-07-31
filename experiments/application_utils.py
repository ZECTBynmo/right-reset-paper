"""Shared text-boundary utilities for the released application experiments."""

from __future__ import annotations

import re
from collections.abc import Sequence

import torch

from experiments.model_utils import nearest_edge


def normalize_record_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def is_word_boundary(
    text: str,
    offsets: Sequence[tuple[int, int]],
    edge: int,
) -> bool:
    """Return false only when a token edge is inside an alphanumeric word."""

    if edge < 0 or edge + 1 >= len(offsets):
        raise IndexError("edge is outside token offsets")
    position = int(offsets[edge + 1][0])
    if position <= 0 or position >= len(text):
        return True
    left = text[position - 1]
    right = text[position]
    return not ((left.isalnum() or left == "_") and (right.isalnum() or right == "_"))


def stream_candidate_edges(
    text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    window: int,
    grid: int = 8,
) -> tuple[list[int], set[int], set[int]]:
    token_count = len(offsets)
    maximum = token_count - int(window) - 1
    sentence_positions = {
        int(match.end()) for match in re.finditer(r"""[.!?]["')\]}]*?(?=\s|$)""", text)
    }
    sentence_edges = {
        edge
        for position in sentence_positions
        if (edge := nearest_edge(offsets, position)) is not None
    }
    grid_edges: set[int] = set()
    for anchor in range(int(grid), token_count, int(grid)):
        local = [
            edge
            for edge in range(max(0, anchor - 4), min(token_count - 1, anchor + 5))
            if is_word_boundary(text, offsets, edge)
        ]
        if local:
            grid_edges.add(
                min(local, key=lambda edge: (abs((edge + 1) - anchor), edge))
            )
    valid = sorted(
        edge
        for edge in sentence_edges | grid_edges
        if 0 <= edge <= maximum and is_word_boundary(text, offsets, edge)
    )
    valid_set = set(valid)
    return valid, sentence_edges & valid_set, grid_edges & valid_set


def average_precision(scores: dict[int, float], positives: set[int]) -> float:
    if not positives:
        return float("nan")
    ordered = sorted(scores, key=lambda edge: -float(scores[edge]))
    hits = 0
    rank = 0
    value = 0.0
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        score = float(scores[ordered[cursor]])
        while end < len(ordered) and float(scores[ordered[end]]) == score:
            end += 1
        group_hits = sum(int(edge in positives) for edge in ordered[cursor:end])
        hits += group_hits
        rank = end
        value += (group_hits / len(positives)) * (hits / rank)
        cursor = end
    return float(value)


def passive_surprisal_scores(
    full_nll: torch.Tensor, edges: Sequence[int], *, horizon: int = 8
) -> dict[int, float]:
    output = {}
    for edge in edges:
        end = min(int(full_nll.numel()), int(edge) + int(horizon))
        output[int(edge)] = float(full_nll[int(edge) : end].mean().item())
    return output


def token_chunks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[Sequence[int]],
) -> list[str]:
    return [
        text[int(offsets[int(start)][0]) : int(offsets[int(end) - 1][1])]
        for start, end in spans
    ]


def overlap_size(left: Sequence[int], right: Sequence[int]) -> int:
    return max(
        0,
        min(int(left[1]), int(right[1])) - max(int(left[0]), int(right[0])),
    )
