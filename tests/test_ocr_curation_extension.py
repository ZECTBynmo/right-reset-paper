from __future__ import annotations

import torch

from experiments.build_flattened_original_control import flatten_original_stream
from experiments.run_ocr_curation_extension import (
    SCORED_METHODS,
    candidate_gold_oracle_spans,
    fixed_effect_slope,
    passive_hidden_scores,
    row_index,
)


def test_passive_hidden_scores_use_adjacent_and_symmetric_windows() -> None:
    hidden = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    scores = passive_hidden_scores(hidden, [1], window=2)
    assert scores["residual_jump"][1] == 1.0
    assert scores["local_hidden_distance"][1] == 1.0


def test_candidate_gold_oracle_obeys_candidates_count_and_hard_lengths() -> None:
    result = {
        "tokens": 300,
        "gold_edges": [99, 199],
        "scores": {"right_reset": {"95": 0.0, "103": 0.0, "194": 0.0, "207": 0.0}},
    }
    assert candidate_gold_oracle_spans(result) == [(0, 96), (96, 195), (195, 300)]


def test_candidate_gold_oracle_uses_global_not_independent_nearest_edges() -> None:
    result = {
        "tokens": 220,
        "gold_edges": [79, 129],
        "scores": {"right_reset": {"79": 0.0, "89": 0.0, "129": 0.0, "169": 0.0}},
    }
    # The exact first join would leave only 50 tokens to the exact second join and is feasible.
    assert candidate_gold_oracle_spans(result) == [(0, 80), (80, 130), (130, 220)]


def test_flattened_original_preserves_records_and_erases_join_cues() -> None:
    stream = {
        "stream_id": "s",
        "text": "alpha\n beta   gamma",
        "record_char_spans": [[0, 11], [12, 20]],
        "record_ids": ["a", "b"],
    }
    output = flatten_original_stream(stream)
    assert output["ocr_record_texts"] == ["alpha beta", "gamma"]
    assert output["text"] == "alpha beta gamma"
    assert output["record_char_spans"] == [[0, 10], [11, 16]]


def test_fixed_effect_slope_removes_domain_intercepts() -> None:
    points = [
        {"domain": "a", "similarity": 0.0, "delta": 10.0},
        {"domain": "a", "similarity": 1.0, "delta": 12.0},
        {"domain": "b", "similarity": 0.0, "delta": -5.0},
        {"domain": "b", "similarity": 1.0, "delta": -3.0},
    ]
    assert fixed_effect_slope(points) == 2.0


def test_row_index_creates_domain_and_stream_levels() -> None:
    rows = [{"domain": "a", "stream_id": "s", "method": "m", "value": 1.0}]
    assert row_index(rows)["a"]["s"]["m"]["value"] == 1.0


def test_scored_methods_exclude_direct_segmenters() -> None:
    assert "sentence_192" not in SCORED_METHODS
    assert "fixed_192" not in SCORED_METHODS
    assert "candidate_gold_oracle" not in SCORED_METHODS
