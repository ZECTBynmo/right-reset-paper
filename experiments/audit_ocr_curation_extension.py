"""Audit and compare the frozen OCR curation extension artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any, Sequence

import numpy as np

from experiments.run_cut_damage import write_csv
from experiments.run_ocr_curation_benchmark import atomic_json
from experiments.run_ocr_curation_extension import (
    ADAPTIVE_METHODS,
    METHODS,
    PRIMARY_METRICS,
    SCORED_METHODS,
)
from experiments.run_open_record_benchmark import sha256_json


CONDITIONS = ("flattened_original", "primary_180dpi", "degraded_110dpi")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def exact_score_match(
    extension: dict[str, dict[str, Any]], base: dict[str, dict[str, Any]]
) -> bool:
    for stream_id, result in extension.items():
        if stream_id not in base:
            return False
        for method, scores in base[stream_id]["scores"].items():
            if result["scores"].get(method) != scores:
                return False
    return True


def validate_condition(
    condition: str,
    corpus: dict[str, Any],
    results: dict[str, dict[str, Any]],
    base: dict[str, dict[str, Any]],
    calibration: dict[str, Any],
    protocol_hash: str,
) -> dict[str, Any]:
    corpus_streams = {str(stream["stream_id"]): stream for stream in corpus["streams"]}
    if set(corpus_streams) != set(results):
        raise AssertionError(f"{condition}: corpus and result stream IDs differ")
    if calibration["protocol_sha256"] != protocol_hash:
        raise AssertionError(f"{condition}: calibration protocol hash differs")
    if calibration["condition"] != condition:
        raise AssertionError(f"{condition}: calibration condition differs")
    if set(calibration["penalties"]) != set(METHODS):
        raise AssertionError(f"{condition}: incomplete calibration penalties")
    if not exact_score_match(results, base):
        raise AssertionError(f"{condition}: retained base scores changed")
    joins = 0
    reachable = 0
    oracle_clean = []
    oracle_partition = []
    for stream_id, result in results.items():
        source = corpus_streams[stream_id]
        if result["record_ids"] != source["record_ids"]:
            raise AssertionError(f"{condition}/{stream_id}: record IDs differ")
        candidates = {int(edge) for edge in result["scores"]["right_reset"]}
        if len(candidates) != int(result["candidate_edges"]):
            raise AssertionError(f"{condition}/{stream_id}: candidate count differs")
        for method in SCORED_METHODS:
            values = result["scores"].get(method)
            if values is None or {int(edge) for edge in values} != candidates:
                raise AssertionError(f"{condition}/{stream_id}/{method}: candidate mask differs")
            if not all(math.isfinite(float(value)) for value in values.values()):
                raise AssertionError(f"{condition}/{stream_id}/{method}: nonfinite score")
        gold_edges = {int(edge) for edge in result["gold_edges"]}
        joins += len(gold_edges)
        reachable += len(gold_edges & candidates)
        methods = result.get("methods", {})
        if set(methods) != set(METHODS):
            raise AssertionError(f"{condition}/{stream_id}: incomplete materialized methods")
        for method in (*ADAPTIVE_METHODS, "candidate_gold_oracle"):
            spans = methods[method]["spans"]
            if spans[0][0] != 0 or spans[-1][1] != int(result["tokens"]):
                raise AssertionError(f"{condition}/{stream_id}/{method}: coverage differs")
            if any(int(right[0]) != int(left[1]) for left, right in zip(spans, spans[1:])):
                raise AssertionError(f"{condition}/{stream_id}/{method}: noncontiguous spans")
            if any(not 48 <= int(end) - int(start) <= 384 for start, end in spans):
                raise AssertionError(f"{condition}/{stream_id}/{method}: hard length violated")
            selected = {int(end) - 1 for _, end in spans[:-1]}
            if not selected <= candidates:
                raise AssertionError(f"{condition}/{stream_id}/{method}: noncandidate cut")
        oracle = methods["candidate_gold_oracle"]["metrics"]
        if int(oracle["predicted_chunks"]) != len(result["gold_spans"]):
            raise AssertionError(f"{condition}/{stream_id}: oracle count differs")
        oracle_clean.append(float(oracle["clean_unit_yield_90"]))
        oracle_partition.append(float(oracle["partition_f1"]))
    return {
        "streams": len(results),
        "records": sum(len(stream["record_ids"]) for stream in corpus["streams"]),
        "joins": joins,
        "candidate_exact_join_recall": reachable / joins,
        "retained_base_scores_exact": True,
        "candidate_masks_identical_across_scored_methods": True,
        "all_open_segments_feasible": True,
        "oracle_mean_clean_unit_yield_90": statistics.fmean(oracle_clean),
        "oracle_mean_partition_f1": statistics.fmean(oracle_partition),
    }


def stratified_ids(
    rows: dict[str, dict[str, dict[str, Any]]], rng: np.random.Generator
) -> list[tuple[str, str]]:
    return [
        (domain, str(stream_id))
        for domain, streams in rows.items()
        for stream_id in rng.choice(sorted(streams), size=len(streams), replace=True)
    ]


def paired_condition_comparisons(
    rows_by_condition: dict[str, Sequence[dict[str, Any]]], *, samples: int, seed: int
) -> list[dict[str, Any]]:
    indexed: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for condition, rows in rows_by_condition.items():
        local: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
        for row in rows:
            local[str(row["domain"])][str(row["stream_id"])][str(row["method"])] = row
        indexed[condition] = local
    reference = indexed["flattened_original"]
    all_ids = [
        (domain, stream_id) for domain, streams in reference.items() for stream_id in streams
    ]
    for condition in CONDITIONS[1:]:
        if {
            (domain, stream_id)
            for domain, streams in indexed[condition].items()
            for stream_id in streams
        } != set(all_ids):
            raise AssertionError(f"{condition}: paired stream IDs differ")
    output = []
    comparisons = (
        ("primary_180dpi", "flattened_original"),
        ("degraded_110dpi", "flattened_original"),
        ("degraded_110dpi", "primary_180dpi"),
    )
    for comparison_index, (left, right) in enumerate(comparisons):
        for metric_index, metric in enumerate(PRIMARY_METRICS):
            rng = np.random.default_rng(seed + comparison_index * 100 + metric_index)
            selections = [stratified_ids(reference, rng) for _ in range(int(samples))]
            for method in METHODS:
                deltas = {
                    (domain, stream_id): float(indexed[left][domain][stream_id][method][metric])
                    - float(indexed[right][domain][stream_id][method][metric])
                    for domain, stream_id in all_ids
                }
                replicates = [
                    statistics.fmean(deltas[stream_id] for stream_id in selection)
                    for selection in selections
                ]
                output.append(
                    {
                        "left": left,
                        "right": right,
                        "method": method,
                        "metric": metric,
                        "delta": statistics.fmean(deltas.values()),
                        "ci_low": float(np.quantile(replicates, 0.025)),
                        "ci_high": float(np.quantile(replicates, 0.975)),
                    }
                )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/ocr_curation_extension_protocol_v1.json"))
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20270714)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = load(args.protocol)
    protocol_hash = sha256_json(protocol)
    paths = {
        "flattened_original": {
            "corpus": args.root / "ocr_curation_corpora/evaluation_flattened_original.json",
            "result": args.root / "ocr_curation_extension_v1_flattened_original",
            "base": args.root / "open_record_benchmark_v2/stream_results.json",
            "calibration": args.root / "ocr_curation_extension_v1_calibration_flattened_original/calibration.json",
        },
        "primary_180dpi": {
            "corpus": args.root / "ocr_curation_corpora/evaluation_primary.json",
            "result": args.root / "ocr_curation_extension_v1_primary",
            "base": args.root / "ocr_curation_v2_primary/stream_results.json",
            "calibration": args.root / "ocr_curation_extension_v1_calibration_primary/calibration.json",
        },
        "degraded_110dpi": {
            "corpus": args.root / "ocr_curation_corpora/evaluation_degraded_110.json",
            "result": args.root / "ocr_curation_extension_v1_degraded_110",
            "base": args.root / "ocr_curation_v2_degraded_110/stream_results.json",
            "calibration": args.root / "ocr_curation_extension_v1_calibration_degraded_110/calibration.json",
        },
    }
    audit: dict[str, Any] = {
        "protocol_sha256": protocol_hash,
        "bootstrap_samples": int(args.samples),
        "bootstrap_seed": int(args.seed),
        "conditions": {},
    }
    rows_by_condition = {}
    record_ids = None
    for condition, local in paths.items():
        corpus = load(local["corpus"])
        results = load(local["result"] / "stream_results.json")
        base = load(local["base"])
        calibration = load(local["calibration"])
        audit["conditions"][condition] = validate_condition(
            condition, corpus, results, base, calibration, protocol_hash
        )
        rows_by_condition[condition] = list(__import__("csv").DictReader(
            (local["result"] / "curation_rows.csv").open(encoding="utf-8")
        ))
        current_ids = {
            str(stream["stream_id"]): tuple(str(value) for value in stream["record_ids"])
            for stream in corpus["streams"]
        }
        if record_ids is None:
            record_ids = current_ids
        elif current_ids != record_ids:
            raise AssertionError(f"{condition}: stream membership or record order differs")
    audit["same_stream_membership_and_record_order"] = True
    comparisons = paired_condition_comparisons(
        rows_by_condition, samples=args.samples, seed=args.seed
    )
    write_csv(args.root / "ocr_curation_extension_v1_condition_comparisons.csv", comparisons)
    audit["condition_comparisons"] = comparisons
    audit["passed"] = True
    atomic_json(args.root / "ocr_curation_extension_v1_audit.json", audit)

    selected = [
        row
        for row in comparisons
        if row["method"] in {"right_reset", "embedding_boundary"}
    ]
    lines = [
        "# OCR curation extension audit",
        "",
        f"- Protocol SHA-256 (canonical JSON): `{protocol_hash}`",
        "- Same streams, record membership, and record order across conditions: **pass**",
        "- Retained base scores exact in all conditions: **pass**",
        "- Candidate masks identical across all scored methods: **pass**",
        "- All open-count and candidate-oracle segmentations obey candidates and hard lengths: **pass**",
        "",
        "| Condition | Candidate join recall | Oracle clean yield | Oracle partition F1 |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        value = audit["conditions"][condition]
        lines.append(
            f"| `{condition}` | {value['candidate_exact_join_recall']:.4f} "
            f"| {value['oracle_mean_clean_unit_yield_90']:.4f} "
            f"| {value['oracle_mean_partition_f1']:.4f} |"
        )
    lines.extend(["", "## Paired condition effects", ""])
    for row in selected:
        lines.append(
            f"- `{row['left']} - {row['right']}`, `{row['method']}`, `{row['metric']}`: "
            f"{row['delta']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        )
    lines.extend(["", "Overall audit: **pass**", ""])
    (args.root / "ocr_curation_extension_v1_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
