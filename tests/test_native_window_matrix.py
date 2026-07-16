from __future__ import annotations

from argparse import Namespace

import pytest

from experiments.run_native_window_matrix import (
    parse_args,
    parse_ints,
    separation_margin,
    validate_args,
)


def test_parse_ints_preserves_order_and_removes_duplicates() -> None:
    assert parse_ints("12,24,12,96") == (12, 24, 96)


def test_cli_defaults_construct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["run_native_window_matrix"])
    args = parse_args()
    assert args.score_windows == (12, 24, 36, 48, 64, 96)
    assert args.evaluation_windows == (12, 24, 36, 48, 64, 96)


def test_separation_margin_compares_internal_and_selected_edges() -> None:
    assert separation_margin({1: 4.0, 2: 1.0, 3: 3.0}, {2}) == pytest.approx(2.5)


def test_window_matrix_requires_common_mask_to_cover_every_horizon() -> None:
    args = Namespace(
        max_sources=10,
        layer_depth=0.75,
        skip=1,
        score_windows=(12, 24, 96),
        evaluation_windows=(12, 24, 96),
        common_eligibility_window=64,
        min_tokens=48,
        target_tokens=96,
        max_atom_tokens=144,
        max_tokens=384,
        rr_batch_size=4,
        output_batch_size=1,
        bootstrap_samples=10,
    )
    with pytest.raises(ValueError, match="common eligibility"):
        validate_args(args)
