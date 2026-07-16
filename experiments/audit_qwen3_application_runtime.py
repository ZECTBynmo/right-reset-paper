"""Audit the Qwen3-4B application runtime result against the scored corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runtime-path",
        type=Path,
        default=Path("results/qwen3_application_runtime_v1/results.json"),
    )
    parser.add_argument(
        "--reference-results-path",
        type=Path,
        default=Path("results/ocr_curation_extension_v1_primary/stream_results.json"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/qwen3_application_runtime_v1/audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = json.loads(args.runtime_path.read_text(encoding="utf-8"))
    reference: dict[str, Any] = json.loads(
        args.reference_results_path.read_text(encoding="utf-8")
    )
    rows = {str(row["stream_id"]): row for row in runtime["streams"]}
    ids_match = set(rows) == set(reference)
    counts_match = ids_match and all(
        int(rows[stream_id]["tokens"]) == int(reference[stream_id]["tokens"])
        and int(rows[stream_id]["candidates"]) == int(reference[stream_id]["candidate_edges"])
        for stream_id in rows
    )
    summary = runtime["summary"]
    total_tokens = sum(int(row["tokens"]) for row in rows.values())
    total_candidates = sum(int(row["candidates"]) for row in rows.values())
    measured = sum(float(row["warm_scorer_seconds"]) for row in rows.values())
    phase_total = sum(float(value) for value in summary["phase_seconds"].values())
    totals_match = (
        total_tokens == int(summary["source_tokens"])
        and total_candidates == int(summary["candidates"])
        and abs(measured - float(summary["measured_warm_scorer_seconds"])) < 1e-9
        and abs(phase_total - measured) < 1e-9
    )
    passed = ids_match and counts_match and totals_match and len(rows) == 60
    payload = {
        "passed": passed,
        "runtime_sha256": sha256_file(args.runtime_path),
        "reference_sha256": sha256_file(args.reference_results_path),
        "stream_ids_match": ids_match,
        "tokens_and_candidates_match_reference": counts_match,
        "summary_totals_match_rows": totals_match,
        "summary": summary,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
