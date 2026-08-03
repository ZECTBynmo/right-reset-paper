"""Recompute and audit the prompted-segmenter calibration and held-out result."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from experiments.model_utils import sha256_file
from experiments.run_ocr_curation_benchmark import atomic_json
from experiments.run_ocr_curation_extension import curation_metrics
from experiments.run_prompted_segmenter import (
    PROTOCOL_PATH,
    paired_summary,
    calibrate_penalty,
    prompt_spans,
    prompted_scores,
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_complete_raw(
    raw: dict[str, Any],
    existing: dict[str, Any],
) -> dict[str, Any]:
    if set(raw) != set(existing):
        raise AssertionError("raw and reference stream IDs differ")
    batch_count = 0
    maximum_peak = 0
    maximum_rss = 0
    minimum_free = 100
    candidate_count = 0
    missing_score_count = 0
    for stream_id, row in raw.items():
        if not bool(row.get("complete")):
            raise AssertionError(f"incomplete raw stream: {stream_id}")
        expected_edges = set(existing[stream_id]["scores"]["right_reset"])
        if set(row["scores"]) != expected_edges:
            raise AssertionError(f"candidate mismatch: {stream_id}")
        values = [float(value) for value in row["scores"].values()]
        candidate_count += len(values)
        missing_score_count += sum(value == -1.0 for value in values)
        if not all(
            math.isfinite(value) and (value == -1.0 or 0.0 <= value <= 1.0)
            for value in values
        ):
            raise AssertionError(f"invalid score: {stream_id}")
        for batch in row["batches"].values():
            batch_count += 1
            diagnostics = batch["diagnostics"]
            if (
                not diagnostics["parse_success"]
                or int(diagnostics["invalid_entries"]) != 0
            ):
                raise AssertionError(f"invalid batch parse: {stream_id}")
            memory = batch["memory"]
            maximum_peak = max(maximum_peak, int(memory["mlx_peak_bytes"]))
            maximum_rss = max(maximum_rss, int(memory["rss_bytes"]))
            minimum_free = min(minimum_free, int(memory["free_percent_after"]))
    return {
        "streams": len(raw),
        "batches": batch_count,
        "candidates": candidate_count,
        "missing_scores": missing_score_count,
        "score_coverage": (candidate_count - missing_score_count) / candidate_count,
        "maximum_mlx_peak_bytes": maximum_peak,
        "maximum_rss_bytes": maximum_rss,
        "minimum_system_free_percent": minimum_free,
    }


def evaluation_rows(
    raw: dict[str, Any],
    existing: dict[str, Any],
    *,
    penalty: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    stream_results = {}
    for stream_id, scores in prompted_scores(raw).items():
        spans = prompt_spans(existing[stream_id], scores, penalty)
        metrics = curation_metrics(existing[stream_id], spans)
        row = {
            "domain": existing[stream_id]["domain"],
            "stream_id": stream_id,
            **metrics,
        }
        rows.append(row)
        stream_results[stream_id] = {
            "domain": row["domain"],
            "spans": [list(span) for span in spans],
            "selected_edges": [int(end) - 1 for _, end in spans[:-1]],
            "metrics": metrics,
            "diagnostics": raw[stream_id]["diagnostics"],
        }
    return rows, stream_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=Path("results/prompted_segmenter_v7_calibration"),
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("results/prompted_segmenter_v7_evaluation"),
    )
    parser.add_argument(
        "--calibration-reference",
        type=Path,
        default=Path(
            "results/ocr_curation_extension_v1_calibration_flattened_original/"
            "stream_results.json"
        ),
    )
    parser.add_argument(
        "--evaluation-reference",
        type=Path,
        default=Path(
            "results/ocr_curation_extension_v1_flattened_original/stream_results.json"
        ),
    )
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/prompted_segmenter_v7_audit.json"),
    )
    args = parser.parse_args()

    calibration_raw = load(args.calibration_dir / "raw_responses.json")
    evaluation_raw = load(args.evaluation_dir / "raw_responses.json")
    calibration_reference = load(args.calibration_reference)
    evaluation_reference = load(args.evaluation_reference)
    calibration_check = assert_complete_raw(calibration_raw, calibration_reference)
    evaluation_check = assert_complete_raw(evaluation_raw, evaluation_reference)

    stored_calibration = load(args.calibration_dir / "calibration.json")
    penalty, curve = calibrate_penalty(
        calibration_reference, prompted_scores(calibration_raw)
    )
    if penalty != float(stored_calibration["penalty"]) or curve != stored_calibration["curve"]:
        raise AssertionError("calibration does not recompute exactly")

    rows, stream_results = evaluation_rows(
        evaluation_raw,
        evaluation_reference,
        penalty=penalty,
    )
    if stream_results != load(args.evaluation_dir / "stream_results.json"):
        raise AssertionError("stream results do not recompute exactly")
    summary, pairwise = paired_summary(
        rows,
        evaluation_reference,
        samples=args.samples,
        seed=args.seed,
    )
    if summary != load(args.evaluation_dir / "summary.json"):
        raise AssertionError("summary does not recompute exactly")
    if pairwise != load(args.evaluation_dir / "pairwise.json"):
        raise AssertionError("pairwise result does not recompute exactly")

    recomputed_domains = {}
    for domain_index, domain in enumerate(sorted({str(row["domain"]) for row in rows})):
        local_summary, local_pairwise = paired_summary(
            [row for row in rows if str(row["domain"]) == domain],
            evaluation_reference,
            samples=args.samples,
            seed=args.seed + 10_000 + domain_index * 100,
        )
        recomputed_domains[domain] = {
            "summary": local_summary,
            "pairwise": local_pairwise,
        }
    if recomputed_domains != load(args.evaluation_dir / "domain_summary.json"):
        raise AssertionError("domain summary does not recompute exactly")

    protocol_hash = sha256_file(PROTOCOL_PATH)
    run_summary = load(args.evaluation_dir / "run_summary.json")
    if run_summary["protocol_sha256"] != protocol_hash:
        raise AssertionError("run summary protocol hash mismatch")

    audit = {
        "status": "pass",
        "protocol": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_hash,
        "calibration": {
            **calibration_check,
            "penalty": penalty,
            "raw_sha256": sha256_file(args.calibration_dir / "raw_responses.json"),
        },
        "evaluation": {
            **evaluation_check,
            "raw_sha256": sha256_file(args.evaluation_dir / "raw_responses.json"),
            "clean_unit_yield_90": next(
                row["mean"] for row in summary if row["metric"] == "clean_unit_yield_90"
            ),
            "partition_f1": next(
                row["mean"] for row in summary if row["metric"] == "partition_f1"
            ),
            "rr_minus_prompted": pairwise,
        },
        "checks": {
            "candidate_sets_match_rr": True,
            "all_scores_valid_or_preregistered_missing_value": True,
            "all_batches_parse_without_invalid_scores": True,
            "calibration_recomputed": True,
            "stream_metrics_recomputed": True,
            "bootstrap_summaries_recomputed": True,
            "protocol_hash_matches": True,
            "memory_guard_respected": bool(
                min(
                    calibration_check["minimum_system_free_percent"],
                    evaluation_check["minimum_system_free_percent"],
                )
                >= 15
            ),
        },
    }
    atomic_json(args.output, audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
