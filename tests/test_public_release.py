from __future__ import annotations

from pathlib import Path

from experiments.audit_public_release import audit_public_release, walk_keys
from experiments.prepare_public_artifacts import redact_stream


def test_redact_stream_replaces_source_text_with_hashes() -> None:
    value = {
        "stream_id": "s",
        "text": "stream text",
        "ocr_record_texts": ["first", "second"],
        "queries": [{"query_id": "q", "text": "query"}],
    }
    output = redact_stream(value)
    assert "text" not in output
    assert "ocr_record_texts" not in output
    assert "text" not in output["queries"][0]
    assert len(output["text_sha256"]) == 64
    assert len(output["record_text_sha256"]) == 2
    assert len(output["queries"][0]["text_sha256"]) == 64
    assert not list(walk_keys(output))


def test_committed_results_are_safe_for_public_release() -> None:
    root = Path(__file__).resolve().parents[1]
    report = audit_public_release(root)
    assert report["passed"], report["violations"]
