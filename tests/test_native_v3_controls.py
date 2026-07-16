from __future__ import annotations

from pathlib import Path

from experiments.run_native_v3_controls import benchmark_command


def test_control_command_preserves_frozen_configuration() -> None:
    payload = {
        "model": {"name": "example/model", "revision": "abc123"},
        "config": {
            "cache_dir": "data/cache",
            "max_sources": 9,
            "chunks_per_source": 2,
            "max_tokens": 288,
            "layer_depth": 0.75,
            "window": 24,
            "skip": 1,
            "min_tokens": 48,
            "max_atom_tokens": 144,
            "target_tokens": 96,
            "length_penalty": 0.1,
            "baseline_window": 8,
            "batch_size": 8,
            "bootstrap_samples": 1000,
            "seed": 7,
            "excluded_seed": 3,
        },
    }
    command = benchmark_command(
        payload,
        output_dir=Path("results/new"),
        device="mps",
        dtype="float16",
    )
    joined = " ".join(command)
    assert "--model example/model" in joined
    assert "--model-revision abc123" in joined
    assert "--max-sources 9" in joined
    assert "--target-tokens 96" in joined
    assert "--rr-position-mode preserve" in joined
    assert "--edge-mode all" in joined
    assert "--bootstrap-samples 10000" in joined
