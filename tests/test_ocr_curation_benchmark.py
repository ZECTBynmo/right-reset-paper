from __future__ import annotations

from experiments.run_ocr_curation_benchmark import partition_metrics


def test_partition_metrics_reward_clean_complete_units() -> None:
    gold = [(0, 100), (100, 200)]
    metrics = partition_metrics(gold, gold, 0.9)
    assert metrics["partition_purity"] == 1.0
    assert metrics["partition_completeness"] == 1.0
    assert metrics["partition_f1"] == 1.0
    assert metrics["clean_unit_yield_90"] == 1.0


def test_partition_metrics_distinguish_contamination_from_fragmentation() -> None:
    gold = [(0, 100), (100, 200)]
    merged = partition_metrics([(0, 200)], gold, 0.9)
    fragmented = partition_metrics([(0, 50), (50, 100), (100, 150), (150, 200)], gold, 0.9)
    assert merged["partition_purity"] == 0.5
    assert merged["partition_completeness"] == 1.0
    assert fragmented["partition_purity"] == 1.0
    assert fragmented["partition_completeness"] == 0.5
    assert merged["partition_f1"] == fragmented["partition_f1"] == 2 / 3
    assert merged["clean_unit_yield_90"] == fragmented["clean_unit_yield_90"] == 0.0
