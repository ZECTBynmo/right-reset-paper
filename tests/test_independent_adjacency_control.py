from __future__ import annotations

import numpy as np

from experiments.build_independent_adjacency_control import record_audit
from experiments.run_open_record_benchmark import Record, group_records


def _record(index: int) -> Record:
    return Record(
        domain="d",
        record_id=str(index),
        text=f"record {index}",
        tokens=64,
        query_id=str(index),
        query_text="q",
        relevant_ids=frozenset({str(index)}),
    )


def test_independent_grouping_uses_supplied_similarity_geometry() -> None:
    records = [_record(index) for index in range(6)]
    embeddings = np.eye(6, dtype=np.float32)
    streams = group_records(
        records, embeddings, domain="d", phase="calibration", stream_count=1, seed=9
    )
    assert len(streams) == 1
    assert 3 <= len(streams[0].records) <= 6
    assert len({record.record_id for record in streams[0].records}) == len(streams[0].records)


def test_record_audit_rejects_reuse_and_cross_phase_overlap() -> None:
    clean = {
        "calibration": [{"record_ids": ["a", "b"]}],
        "evaluation": [{"record_ids": ["c", "d"]}],
    }
    assert record_audit(clean)["passed"]
    repeated = {
        "calibration": [{"record_ids": ["a", "a"]}],
        "evaluation": [{"record_ids": ["a", "d"]}],
    }
    assert not record_audit(repeated)["passed"]
