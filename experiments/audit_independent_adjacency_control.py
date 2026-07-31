"""Audit the E5-packed flattened-record construction control."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

from experiments.run_ocr_curation_extension import SCORED_METHODS, sha256_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def feasible_partition(spans: Sequence[Sequence[int]], token_count: int) -> bool:
    if not spans or int(spans[0][0]) != 0 or int(spans[-1][1]) != token_count:
        return False
    for index, (start, end) in enumerate(spans):
        if int(end) <= int(start) or int(end) - int(start) < 48 or int(end) - int(start) > 384:
            return False
        if index and int(start) != int(spans[index - 1][1]):
            return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol-path",
        type=Path,
        default=Path("experiments/independent_adjacency_protocol_v1.json"),
    )
    parser.add_argument(
        "--construction-dir", type=Path, default=Path("results/independent_adjacency_v1")
    )
    parser.add_argument(
        "--corpus-manifest-dir",
        type=Path,
        default=Path("results/corpus_manifests"),
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=Path("results/independent_adjacency_v1_calibration"),
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("results/independent_adjacency_v1_evaluation"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/independent_adjacency_v1_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads((args.construction_dir / "manifest.json").read_text(encoding="utf-8"))
    canonical_hash = sha256_json(protocol)
    raw_hash = sha256_file(args.protocol_path)
    phases: dict[str, Any] = {}
    all_passed = True
    phase_record_sets: dict[str, set[str]] = {}
    for phase, expected_streams, score_dir in (
        ("calibration", 15, args.calibration_dir),
        ("evaluation", 60, args.evaluation_dir),
    ):
        corpus = json.loads(
            (args.corpus_manifest_dir / f"e5_{phase}.json").read_text(encoding="utf-8")
        )
        if not corpus.get("public_release_redacted"):
            raise AssertionError(f"{phase}: expected a text-free public corpus manifest")
        source = corpus["streams"]
        registration = json.loads((score_dir / "preregistration.json").read_text(encoding="utf-8"))
        results = json.loads((score_dir / "stream_results.json").read_text(encoding="utf-8"))
        ids = [str(value) for stream in source for value in stream["record_ids"]]
        phase_record_sets[phase] = set(ids)
        stream_map = {str(stream["stream_id"]): stream for stream in source}
        corpus_map = {str(stream["stream_id"]): stream for stream in corpus["streams"]}
        stream_ids_match = set(stream_map) == set(corpus_map) == set(results)
        records_match = all(
            corpus_map[stream_id]["record_ids"] == stream_map[stream_id]["record_ids"]
            and results[stream_id]["record_ids"] == stream_map[stream_id]["record_ids"]
            for stream_id in stream_map
        )
        masks_match = True
        partitions_feasible = True
        selected_edges_valid = True
        for result in results.values():
            masks = [set(result["scores"][method]) for method in SCORED_METHODS]
            masks_match &= all(mask == masks[0] for mask in masks[1:])
            candidate = {int(value) for value in masks[0]}
            for method, value in result["methods"].items():
                partitions_feasible &= feasible_partition(value["spans"], int(result["tokens"]))
                if method not in {"sentence_192", "fixed_192"}:
                    selected_edges_valid &= all(
                        int(edge) in candidate for edge in value["selected_edges"]
                    )
        local_passed = all(
            (
                len(source) == expected_streams,
                len(ids) == len(set(ids)),
                stream_ids_match,
                records_match,
                masks_match,
                partitions_feasible,
                selected_edges_valid,
                registration["runtime"]["corpus_sha256"]
                == corpus["source_file_sha256"],
                manifest["files"][f"{phase}_corpus.json"]
                == corpus["source_file_sha256"],
            )
        )
        all_passed &= local_passed
        phases[phase] = {
            "passed": local_passed,
            "streams": len(source),
            "records": len(ids),
            "unique_records": len(set(ids)),
            "stream_ids_match": stream_ids_match,
            "record_membership_and_order_match": records_match,
            "candidate_masks_identical_across_scored_methods": masks_match,
            "all_partitions_feasible": partitions_feasible,
            "all_selected_edges_valid": selected_edges_valid,
        }

    overlap = len(phase_record_sets["calibration"] & phase_record_sets["evaluation"])
    all_passed &= overlap == 0
    rows = read_rows(args.evaluation_dir / "method_summary.csv")
    summary = {
        (row["method"], row["metric"]): {
            "mean": float(row["mean"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
        }
        for row in rows
    }
    pairwise = json.loads((args.evaluation_dir / "pairwise.json").read_text(encoding="utf-8"))
    key_results = {
        "right_reset_clean": summary[("right_reset", "clean_unit_yield_90")],
        "embedding_clean": summary[("embedding_boundary", "clean_unit_yield_90")],
        "right_reset_partition_f1": summary[("right_reset", "partition_f1")],
        "embedding_partition_f1": summary[("embedding_boundary", "partition_f1")],
        "right_reset_minus_embedding_clean": pairwise["clean_unit_yield_90"][
            "right_reset_minus_embedding_boundary"
        ],
        "right_reset_minus_embedding_partition_f1": pairwise["partition_f1"][
            "right_reset_minus_embedding_boundary"
        ],
        "right_reset_minus_observed_lr_clean": pairwise["clean_unit_yield_90"][
            "right_reset_minus_observed_token_lr"
        ],
        "right_reset_minus_observed_lr_partition_f1": pairwise["partition_f1"][
            "right_reset_minus_observed_token_lr"
        ],
    }
    e5_distinct_from_bge = (
        protocol["construction"]["packing_model"] != protocol["bge_baseline"]["model"]
    )
    all_passed &= e5_distinct_from_bge
    evaluation_streams = json.loads(
        (args.corpus_manifest_dir / "e5_evaluation.json").read_text(encoding="utf-8")
    )["streams"]
    payload = {
        "passed": all_passed,
        "protocol_canonical_sha256": canonical_hash,
        "protocol_file_sha256": raw_hash,
        "manifest_protocol_file_sha256_matches": manifest["protocol_sha256"] == raw_hash,
        "packing_model_distinct_from_bge_baseline": e5_distinct_from_bge,
        "calibration_evaluation_record_overlap": overlap,
        "phases": phases,
        "evaluation_mean_e5_adjacency_similarity": statistics.fmean(
            float(value)
            for stream in evaluation_streams
            for value in stream["selection_adjacent_similarities"]
        ),
        "evaluation_mean_bge_adjacency_similarity": statistics.fmean(
            float(value)
            for stream in evaluation_streams
            for value in stream["bge_adjacent_similarities"]
        ),
        "key_results": key_results,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = [
        "# Independent-adjacency audit",
        "",
        f"- Passed: **{all_passed}**",
        f"- Calibration/evaluation record overlap: `{overlap}`",
        f"- Evaluation E5 adjacency cosine: `{payload['evaluation_mean_e5_adjacency_similarity']:.4f}`",
        f"- Evaluation BGE adjacency cosine: `{payload['evaluation_mean_bge_adjacency_similarity']:.4f}`",
        f"- RR clean-unit yield: `{key_results['right_reset_clean']['mean']:.4f}`",
        f"- BGE clean-unit yield: `{key_results['embedding_clean']['mean']:.4f}`",
        f"- Paired clean-unit gain: `{key_results['right_reset_minus_embedding_clean']['delta']:.4f}` "
        f"[`{key_results['right_reset_minus_embedding_clean']['ci_low']:.4f}`, "
        f"`{key_results['right_reset_minus_embedding_clean']['ci_high']:.4f}`]",
        f"- Paired partition-F1 gain: `{key_results['right_reset_minus_embedding_partition_f1']['delta']:.4f}` "
        f"[`{key_results['right_reset_minus_embedding_partition_f1']['ci_low']:.4f}`, "
        f"`{key_results['right_reset_minus_embedding_partition_f1']['ci_high']:.4f}`]",
        "",
    ]
    args.output_path.with_suffix(".md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
