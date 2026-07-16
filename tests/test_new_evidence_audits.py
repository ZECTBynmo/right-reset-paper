from __future__ import annotations

from experiments.audit_independent_adjacency_control import feasible_partition


def test_feasible_partition_checks_coverage_contiguity_and_lengths() -> None:
    assert feasible_partition([[0, 80], [80, 160]], 160)
    assert not feasible_partition([[0, 80], [81, 160]], 160)
    assert not feasible_partition([[0, 40], [40, 160]], 160)
    assert not feasible_partition([[0, 80], [80, 500]], 500)
