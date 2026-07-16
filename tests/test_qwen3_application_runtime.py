from __future__ import annotations

from experiments.benchmark_qwen3_application_runtime import memory_snapshot


def test_memory_snapshot_has_stable_keys_on_cpu() -> None:
    value = memory_snapshot("cpu")
    assert set(value) == {"driver_bytes", "current_bytes", "process_max_rss_bytes"}
    assert value["driver_bytes"] is None
    assert value["current_bytes"] is None
    assert int(value["process_max_rss_bytes"]) > 0
