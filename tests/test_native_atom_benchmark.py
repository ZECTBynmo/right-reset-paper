from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from experiments.run_native_atom_benchmark import (
    METHODS,
    is_word_boundary,
    mean_window_surprisal_scores,
    method_segments,
    native_output_damage,
    ppl_minimum_scores,
    summarize,
)


class PositionSensitiveContextFreeModel:
    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        use_cache: bool,
    ) -> SimpleNamespace:
        if position_ids is None:
            position_ids = torch.arange(input_ids.size(1)).unsqueeze(0).expand_as(input_ids)
        vocabulary = 32
        logits = torch.zeros((*input_ids.shape, vocabulary), dtype=torch.float32)
        predicted = (input_ids + position_ids + 1) % vocabulary
        logits.scatter_(-1, predicted.unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=logits)


def test_native_output_damage_is_zero_without_context_dependence() -> None:
    backend = SimpleNamespace(
        model=PositionSensitiveContextFreeModel(),
        device=torch.device("cpu"),
    )
    kl, nll = native_output_damage(
        backend,
        torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long),
        [1, 2],
        window=4,
        skip=1,
        batch_size=2,
    )
    assert kl == pytest.approx({1: 0.0, 2: 0.0}, abs=1.0e-7)
    assert nll == pytest.approx({1: 0.0, 2: 0.0}, abs=1.0e-7)


def test_mean_window_surprisal_uses_output_aligned_tokens() -> None:
    scores = mean_window_surprisal_scores(
        torch.arange(9, dtype=torch.float32),
        [1, 2],
        window=4,
        skip=1,
    )
    assert scores == pytest.approx({1: 3.5, 2: 4.5})


def test_output_kl_oracle_is_literal_raw_damage_optimum() -> None:
    token_count = 12
    damage = {edge: 10.0 for edge in range(token_count - 1)}
    damage[1] = 0.0  # boundary 2
    damage[7] = 0.0  # boundary 8
    damage[3] = 0.1  # boundary 4, favored only by a strong soft length prior
    spans = method_segments(
        method="output_kl_oracle",
        token_count=token_count,
        scores={edge: -value for edge, value in damage.items()},
        atom_count=3,
        min_tokens=2,
        max_tokens=6,
        target_tokens=4,
        length_penalty=100.0,
    )
    selected = [end - 1 for _, end in spans[:-1]]
    feasible_sums = []
    for first in range(2, 7):
        for second in range(first + 2, min(first + 6, 10) + 1):
            if 2 <= token_count - second <= 6:
                feasible_sums.append(damage[first - 1] + damage[second - 1])
    assert sum(damage[edge] for edge in selected) == pytest.approx(min(feasible_sums))
    assert selected == [1, 7]


def test_ppl_minimum_prefers_local_sentence_loss_minimum() -> None:
    text = "A one. B two. C three."
    offsets = [(0, 1), (2, 6), (7, 8), (9, 13), (14, 15), (16, 22)]
    full_nll = torch.tensor([math.log(3.0), 0.0, 0.0, math.log(3.0), math.log(3.0)])
    scores = ppl_minimum_scores(text, offsets, full_nll, [1, 2, 3, 4])
    assert scores[3] > scores[1]
    assert scores[3] > scores[2]
    assert scores[3] > scores[4]


def test_native_summary_excludes_target_oracle_from_superiority_test() -> None:
    rows = []
    for source in ("a", "b"):
        for method in METHODS:
            kl_margin = 0.0
            if method == "right_reset":
                kl_margin = 1.0
            elif method == "output_kl_oracle":
                kl_margin = 2.0
            rows.append(
                {
                    "source": source,
                    "doc_id": f"{source}:0",
                    "method": method,
                    "kl_separation_margin": kl_margin,
                    "nll_separation_margin": 1.0 if method == "right_reset" else 0.0,
                    "mean_selected_kl": 0.0,
                    "mean_selected_nll_delta": 0.0,
                }
            )
    summary, assessment = summarize(rows, bootstrap_samples=50, seed=3)
    assert len(summary) == len(METHODS)
    assert assessment["right_reset"] == pytest.approx(1.0)
    assert assessment["output_kl_oracle_upper_bound"] == pytest.approx(2.0)
    assert assessment["fraction_of_oracle_margin"] == pytest.approx(0.5)
    assert assessment["paired_delta"] == pytest.approx(1.0)
    assert assessment["passes_frozen_criteria"] is True


def test_word_boundary_filter_excludes_subword_edges() -> None:
    text = "auto graph x_y"
    offsets = [(0, 2), (2, 4), (4, 10), (11, 12), (12, 14)]
    assert is_word_boundary(text, offsets, 0) is False
    assert is_word_boundary(text, offsets, 1) is True
    assert is_word_boundary(text, offsets, 2) is True
    assert is_word_boundary(text, offsets, 3) is False
