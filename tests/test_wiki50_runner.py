import pytest
import torch

from experiments.run_wiki50_benchmark import (
    aggregate_rows,
    calibration_threshold,
    lexical_distance,
    metric_parts,
    passive_hidden_scores,
    segment_masses,
    sentence_end_positions,
    uniform_predictions,
)


def test_sentence_end_positions_include_joined_spaces() -> None:
    assert sentence_end_positions(["One.", "Two words.", "Three."]) == [4, 15, 22]


def test_segment_masses_and_pk_identity() -> None:
    assert segment_masses(10, {1, 5}) == [2, 4, 4]
    parts = metric_parts(10, {1, 5}, {1, 5})
    assert parts["pk_false"] == 0
    assert aggregate_rows([parts])["Pk"] == 0.0


def test_calibration_uses_global_threshold() -> None:
    documents = [
        {
            "document_id": "a",
            "sentences": ["a", "b", "c", "d"],
            "internal_boundary_sentences": [1],
        },
        {
            "document_id": "b",
            "sentences": ["a", "b", "c", "d"],
            "internal_boundary_sentences": [2],
        },
    ]
    scores = {
        "a": {0: 0.1, 1: 0.9, 2: 0.2},
        "b": {0: 0.1, 1: 0.2, 2: 0.8},
    }
    result = calibration_threshold(documents, scores)
    assert result["threshold"] == 0.8
    assert result["Pk"] == 0.0


def test_passive_hidden_scores_use_sentence_to_token_mapping() -> None:
    hidden = torch.eye(4)
    scores = passive_hidden_scores(hidden, {0: 1}, window=1)
    assert scores["residual_jump"][0] == 1.0
    assert scores["local_hidden_distance"][0] == 1.0


def test_lexical_distance_and_uniform_predictions() -> None:
    assert lexical_distance("a b", "a b") == pytest.approx(0.0)
    assert lexical_distance("a", "b") == 1.0
    assert uniform_predictions(10, 3.0) == {2, 5, 8}
