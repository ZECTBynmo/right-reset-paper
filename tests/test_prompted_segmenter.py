import json

import pytest

from experiments.run_prompted_segmenter import (
    MemoryWatchdog,
    calibrate_penalty,
    extract_json_object,
    marked_candidate_text,
    marked_candidate_window,
    paired_summary,
    parse_score_response,
)


def test_marked_candidate_text_preserves_mapping_and_order() -> None:
    text = "alpha beta gamma"
    offsets = [(0, 5), (6, 10), (11, 16)]
    marked, mapping = marked_candidate_text(text, offsets, [0, 1])
    assert mapping == {"C001": 0, "C002": 1}
    assert marked == "alpha ⟦C001⟧beta ⟦C002⟧gamma"


def test_extract_json_object_accepts_code_fence_wrapper() -> None:
    assert extract_json_object('```json\n{"boundaries":[]}\n```') == {"boundaries": []}


def test_parse_score_response_is_strict_and_clips() -> None:
    text = json.dumps(
        {
            "scores": {
                "c001": 0.4,
                "C002": 2.0,
                "C999": 0.5,
                "C003": "nan",
            }
        }
    )
    scores, diagnostics = parse_score_response(
        text,
        {"C001": 7, "C002": 15, "C003": 23, "C004": 31},
    )
    assert scores == {7: 0.4, 15: 1.0, 23: -1.0, 31: -1.0}
    assert diagnostics == {
        "parse_success": True,
        "reported_scores": 4,
        "accepted_scores": 2,
        "invalid_entries": 2,
        "missing_scores": 2,
    }


def test_malformed_response_proposes_no_boundaries() -> None:
    scores, diagnostics = parse_score_response(
        "not json", {"C001": 7, "C002": 15}
    )
    assert scores == {7: -1.0, 15: -1.0}
    assert diagnostics["parse_success"] is False


def test_empty_score_map_is_valid_but_missing() -> None:
    scores, diagnostics = parse_score_response(
        '{"scores":{}}', {"C001": 7, "C002": 15}
    )
    assert scores == {7: -1.0, 15: -1.0}
    assert diagnostics["parse_success"] is True
    assert diagnostics["missing_scores"] == 2


def test_marked_candidate_window_uses_bounded_context_and_global_ids() -> None:
    text = "zero one two three four five six seven eight nine ten"
    offsets = []
    cursor = 0
    for word in text.split():
        start = text.index(word, cursor)
        offsets.append((start, start + len(word)))
        cursor = start + len(word)
    marked, mapping = marked_candidate_window(
        text,
        offsets,
        [3, 4],
        marker_offset=12,
        left_context=2,
        right_context=2,
    )
    assert mapping == {"C013": 3, "C014": 4}
    assert marked == "two three ⟦C013⟧four ⟦C014⟧five six"


def test_memory_watchdog_counts_only_consecutive_low_samples() -> None:
    samples = iter([10, 50, 10, 10])
    watchdog = MemoryWatchdog(
        minimum_percent=20,
        interval_seconds=0.001,
        free_percentage=lambda: next(samples),
    )
    assert watchdog.minimum_percent == 20


def test_calibration_uses_frozen_lexicographic_tie_break(monkeypatch: pytest.MonkeyPatch) -> None:
    existing = {"s": {"tokens": 100}}
    scores = {"s": {7: 0.5}}

    def fake_objective(_existing, _scores, penalty):
        return {
            "clean_unit_yield_90": 1.0,
            "partition_f1": 1.0,
            "count_mae": 0.0,
        }

    monkeypatch.setattr(
        "experiments.run_prompted_segmenter.calibration_objective", fake_objective
    )
    penalty, curve = calibrate_penalty(existing, scores)
    assert penalty == 1.0
    assert len(curve) == 41


def test_paired_summary_is_invariant_to_row_order() -> None:
    rows = [
        {
            "domain": "b",
            "stream_id": "2",
            "clean_unit_yield_90": 0.2,
            "partition_f1": 0.6,
            "partition_purity": 0.7,
            "partition_completeness": 0.5,
            "clean_unit_yield_80": 0.3,
            "record_reconstruction_f1": 0.4,
            "exact_f1": 0.1,
            "tolerant_f1_8": 0.2,
            "predicted_chunks": 3.0,
            "count_mae": 1.0,
            "count_signed_bias": 1.0,
        },
        {
            "domain": "a",
            "stream_id": "1",
            "clean_unit_yield_90": 0.4,
            "partition_f1": 0.8,
            "partition_purity": 0.9,
            "partition_completeness": 0.7,
            "clean_unit_yield_80": 0.5,
            "record_reconstruction_f1": 0.6,
            "exact_f1": 0.2,
            "tolerant_f1_8": 0.3,
            "predicted_chunks": 4.0,
            "count_mae": 0.0,
            "count_signed_bias": 0.0,
        },
    ]
    existing = {
        "1": {
            "methods": {
                "right_reset": {
                    "metrics": {"clean_unit_yield_90": 0.7, "partition_f1": 0.9}
                }
            }
        },
        "2": {
            "methods": {
                "right_reset": {
                    "metrics": {"clean_unit_yield_90": 0.5, "partition_f1": 0.7}
                }
            }
        },
    }
    assert paired_summary(rows, existing, samples=50, seed=7) == paired_summary(
        list(reversed(rows)), existing, samples=50, seed=7
    )
