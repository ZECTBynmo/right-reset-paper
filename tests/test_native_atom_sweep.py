from __future__ import annotations

import json

import pytest

from experiments.summarize_native_atom_sweep import summarize_runs


def test_native_sweep_separates_standard_and_behavioral_comparators(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    payload = {
        "model": {"name": "model", "layer": 3},
        "documents": 4,
        "sources": 2,
        "method_summary": [
            {"method": "right_reset", "mean_kl_margin": 0.8},
            {"method": "output_kl_oracle", "mean_kl_margin": 1.0},
            {"method": "output_nll_invariance", "mean_kl_margin": 0.9},
            {"method": "attention_isolation", "mean_kl_margin": 0.2},
            {"method": "window_surprisal", "mean_kl_margin": 0.3},
        ],
        "assessment": {
            "right_reset": 0.8,
            "right_reset_ci": [0.6, 1.0],
            "output_kl_oracle_upper_bound": 1.0,
            "fraction_of_oracle_margin": 0.8,
            "positive_margin_sources": 2,
            "passes_frozen_criteria": False,
        },
    }
    (run / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
    rows, aggregate = summarize_runs([run])
    assert rows[0]["rr_gain_over_best_standard"] == pytest.approx(0.5)
    assert rows[0]["rr_gain_over_output_nll"] == pytest.approx(-0.1)
    assert rows[0]["rr_gain_over_best_likelihood"] == pytest.approx(0.5)
    assert aggregate["models_rr_beats_best_standard"] == 1
    assert aggregate["models_rr_beats_output_nll"] == 0
    assert aggregate["models_rr_beats_best_likelihood_prior"] == 1
