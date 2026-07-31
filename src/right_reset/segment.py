from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkSpan:
    start: int
    end: int

    @property
    def token_count(self) -> int:
        return int(self.end) - int(self.start)


def calibrate_boundary_strengths(
    strength: Sequence[float | None],
    *,
    method: str = "percentile",
) -> list[float | None]:
    """Put valid boundary scores on a model-independent utility scale.

    ``percentile`` maps valid scores to average ranks in ``[0, 1]`` and keeps
    invalid boundaries as ``None``. ``raw`` validates and returns the original
    finite scores.
    """

    values: list[float | None] = []
    for value in strength:
        if value is None:
            values.append(None)
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("boundary strengths must be finite or None")
        values.append(number)

    mode = str(method)
    if mode == "raw":
        return values
    if mode != "percentile":
        raise ValueError("strength calibration must be 'raw' or 'percentile'")

    valid = [(index, value) for index, value in enumerate(values) if value is not None]
    if not valid:
        return values
    if len(valid) == 1:
        only = list(values)
        only[valid[0][0]] = 0.5
        return only

    ordered = sorted(valid, key=lambda item: float(item[1]))
    calibrated = list(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        average_rank = (cursor + end - 1) / 2.0
        percentile = float(average_rank / (len(ordered) - 1))
        for index, _value in ordered[cursor:end]:
            calibrated[index] = percentile
        cursor = end
    return calibrated


def _validate_segmentation_config(
    *,
    min_tokens: int,
    max_tokens: int,
    target_tokens: int,
    segment_penalty: float,
    length_penalty: float,
) -> tuple[int, int, float]:
    min_len = int(min_tokens)
    max_len = int(max_tokens)
    target = float(target_tokens)
    if min_len < 1:
        raise ValueError("min_tokens must be at least 1")
    if max_len < min_len:
        raise ValueError("max_tokens must be greater than or equal to min_tokens")
    if target < min_len or target > max_len:
        raise ValueError("target_tokens must be between min_tokens and max_tokens")
    if not math.isfinite(float(segment_penalty)) or float(segment_penalty) < 0.0:
        raise ValueError("segment_penalty must be finite and non-negative")
    if not math.isfinite(float(length_penalty)) or float(length_penalty) < 0.0:
        raise ValueError("length_penalty must be finite and non-negative")
    return min_len, max_len, target


def segment_tokens(
    *,
    token_count: int,
    strength: Sequence[float | None],
    min_tokens: int,
    max_tokens: int,
    target_tokens: int,
    segment_penalty: float,
    length_penalty: float,
) -> list[ChunkSpan]:
    """Choose a globally optimal valid segmentation from boundary utilities.

    ``strength[i]`` scores the boundary between tokens ``i`` and ``i + 1``.
    ``None`` marks a boundary that cannot be selected. All spans satisfy the
    configured minimum and maximum lengths, except that an entire document
    shorter than ``min_tokens`` is returned as one span.
    """

    n = int(token_count)
    if n < 0:
        raise ValueError("token_count must be non-negative")
    if len(strength) != max(0, n - 1):
        raise ValueError("strength must contain exactly token_count - 1 values")
    min_len, max_len, target = _validate_segmentation_config(
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        target_tokens=target_tokens,
        segment_penalty=segment_penalty,
        length_penalty=length_penalty,
    )
    if n == 0:
        return []
    if n < min_len:
        return [ChunkSpan(0, n)]

    utilities: list[float | None] = []
    for value in strength:
        if value is None:
            utilities.append(None)
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("boundary strengths must be finite or None")
        utilities.append(number)

    dp = [float("-inf")] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    for end in range(min_len, n + 1):
        if end < n and utilities[end - 1] is None:
            continue
        start_min = max(0, end - max_len)
        start_max = end - min_len
        cut_score = 0.0 if end == n else float(utilities[end - 1])
        for start in range(start_min, start_max + 1):
            if not math.isfinite(dp[start]):
                continue
            length = end - start
            length_cost = float(length_penalty) * abs(math.log(float(length) / target))
            score = dp[start] + cut_score - float(segment_penalty) - length_cost
            if score > dp[end]:
                dp[end] = score
                prev[end] = start

    if prev[n] < 0:
        raise ValueError(
            "no segmentation satisfies the length constraints and valid-boundary mask"
        )

    spans: list[ChunkSpan] = []
    cursor = n
    while cursor > 0:
        start = prev[cursor]
        if start < 0:
            raise RuntimeError("invalid segmentation backtrace")
        spans.append(ChunkSpan(start, cursor))
        cursor = start
    spans.reverse()
    return spans
