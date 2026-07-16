from __future__ import annotations

import pytest

from experiments.run_native_persistence import prediction_range, separation_margin


def test_prediction_range_is_disjoint_from_scoring_window() -> None:
    values = prediction_range(score_window=24, evaluation_window=96)
    assert values.start == 24
    assert values.stop == 95
    assert len(values) == 71


def test_prediction_range_rejects_no_tail() -> None:
    with pytest.raises(ValueError):
        prediction_range(score_window=24, evaluation_window=25)


def test_separation_margin_prefers_low_damage_cuts() -> None:
    assert separation_margin({1: 3.0, 2: 1.0, 3: 2.0}, {2}) == pytest.approx(1.5)
