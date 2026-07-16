"""OCR-flattened structure-recovery benchmark for data curation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

from experiments.run_cut_damage import write_csv
from experiments.run_hidden_record_boundary import overlap_size, stream_candidate_edges
from experiments.run_open_record_benchmark import (
    ADAPTIVE_METHODS,
    BOUNDARY_METRICS,
    CONVENTIONAL,
    COUNTERFACTUAL,
    DOMAINS,
    METHODS,
    PENALTY_GRID,
    Record,
    Stream,
    StreamQuery,
    boundary_f1,
    method_spans,
    reconstruction_f1,
    score_stream,
    sha256_json,
    summarize_family,
)
from experiments.run_qasper_retrieval import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embedding_boundary_scores,
    encode_offsets,
    load_embedder,
    resolved_device,
    sha256_file,
)
from right_reset_atomizer.hidden import HFHiddenBackend


PROTOCOL_PATH = Path("experiments/ocr_curation_protocol_v1.json")
CURATION_METRICS = (
    "clean_unit_yield_90",
    "partition_f1",
    "partition_purity",
    "partition_completeness",
    "clean_unit_yield_80",
    "record_reconstruction_f1",
    "exact_f1",
    "tolerant_f1_8",
    "count_abs_error",
)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def clear_memory(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def load_ocr_streams(path: Path) -> tuple[dict[str, Any], list[Stream]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    streams: list[Stream] = []
    for value in payload["streams"]:
        records = tuple(
            Record(
                domain=str(value["domain"]),
                record_id=str(record_id),
                text=str(value["ocr_record_texts"][index]),
                tokens=0,
                query_id="",
                query_text="",
                relevant_ids=frozenset(),
            )
            for index, record_id in enumerate(value["record_ids"])
        )
        queries = tuple(
            StreamQuery(
                query_id=str(query["query_id"]),
                text=str(query["text"]),
                relevant_indices=tuple(int(index) for index in query["relevant_indices"]),
            )
            for query in value.get("queries", [])
        )
        streams.append(
            Stream(
                domain=str(value["domain"]),
                stream_id=str(value["stream_id"]),
                records=records,
                text=str(value["text"]),
                record_char_spans=tuple(
                    (int(start), int(end)) for start, end in value["record_char_spans"]
                ),
                queries=queries,
                adjacent_similarities=tuple(float(item) for item in value["adjacent_similarities"]),
            )
        )
    return payload, streams


def partition_metrics(
    predicted: Sequence[Sequence[int]], gold: Sequence[Sequence[int]], threshold: float
) -> dict[str, float]:
    total = sum(int(end) - int(start) for start, end in gold)
    purity_mass = sum(
        max((overlap_size(predicted_span, gold_span) for gold_span in gold), default=0)
        for predicted_span in predicted
    )
    completeness_mass = sum(
        max((overlap_size(gold_span, predicted_span) for predicted_span in predicted), default=0)
        for gold_span in gold
    )
    purity = purity_mass / total if total else 0.0
    completeness = completeness_mass / total if total else 0.0
    f1 = 0.0 if purity + completeness == 0 else 2 * purity * completeness / (purity + completeness)
    usable = 0
    for gold_span in gold:
        gold_length = int(gold_span[1]) - int(gold_span[0])
        found = False
        for predicted_span in predicted:
            predicted_length = int(predicted_span[1]) - int(predicted_span[0])
            overlap = overlap_size(gold_span, predicted_span)
            if overlap / gold_length >= threshold and overlap / predicted_length >= threshold:
                found = True
                break
        usable += int(found)
    return {
        "partition_purity": float(purity),
        "partition_completeness": float(completeness),
        "partition_f1": float(f1),
        f"clean_unit_yield_{int(threshold * 100)}": usable / len(gold) if gold else 0.0,
    }


def curation_metrics(result: dict[str, Any], spans: Sequence[Sequence[int]]) -> dict[str, float]:
    gold_spans = result["gold_spans"]
    selected = [int(end) - 1 for _, end in spans[:-1]]
    gold_edges = [int(value) for value in result["gold_edges"]]
    metrics = {
        **partition_metrics(spans, gold_spans, 0.90),
        "clean_unit_yield_80": partition_metrics(spans, gold_spans, 0.80)["clean_unit_yield_80"],
        "record_reconstruction_f1": reconstruction_f1(spans, gold_spans),
        "exact_f1": boundary_f1(selected, gold_edges, 0),
        "tolerant_f1_8": boundary_f1(selected, gold_edges, 8),
        "count_abs_error": float(abs(len(spans) - len(gold_spans))),
        "predicted_chunks": float(len(spans)),
    }
    return metrics


def materialize_rows(
    results: dict[str, dict[str, Any]], penalties: dict[str, float]
) -> list[dict[str, Any]]:
    rows = []
    for result in results.values():
        result["methods"] = {}
        for method in METHODS:
            spans = method_spans(result, method, float(penalties[method]))
            metrics = curation_metrics(result, spans)
            result["methods"][method] = {
                "spans": [list(span) for span in spans],
                "selected_edges": [int(end) - 1 for _, end in spans[:-1]],
                "metrics": metrics,
            }
            rows.append(
                {
                    "domain": result["domain"],
                    "stream_id": result["stream_id"],
                    "method": method,
                    **metrics,
                }
            )
    return rows


def calibrate_penalties(
    results: dict[str, dict[str, Any]]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    penalties: dict[str, float] = {}
    curves: list[dict[str, Any]] = []
    for method in ADAPTIVE_METHODS:
        candidates = []
        for penalty in PENALTY_GRID:
            metrics = [
                curation_metrics(result, method_spans(result, method, float(penalty)))
                for result in results.values()
            ]
            values = {
                "clean_unit_yield_90": statistics.fmean(
                    value["clean_unit_yield_90"] for value in metrics
                ),
                "partition_f1": statistics.fmean(value["partition_f1"] for value in metrics),
                "count_abs_error": statistics.fmean(value["count_abs_error"] for value in metrics),
            }
            curves.append({"method": method, "penalty": float(penalty), **values})
            candidates.append(
                (
                    values["clean_unit_yield_90"],
                    values["partition_f1"],
                    -values["count_abs_error"],
                    float(penalty),
                )
            )
        penalties[method] = max(candidates)[3]
    for method in ("sentence_192", "fixed_192", "oracle_records"):
        penalties[method] = 0.0
    return penalties, curves


def summarize(
    rows: Sequence[dict[str, Any]], *, samples: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary, assessments = summarize_family(
        rows,
        CURATION_METRICS,
        family="ocr_curation",
        retriever=None,
        samples=samples,
        seed=seed,
    )
    clean = assessments["clean_unit_yield_90"]
    partition = assessments["partition_f1"]
    gates = {
        "primary_rr": bool(
            clean["rr_ci_low"] > 0
            and all(value > 0 for value in clean["rr_domain_differences"].values())
        ),
        "framework": bool(
            partition["ci_low"] > 0
            and all(value > 0 for value in partition["domain_differences"].values())
        ),
    }
    assessments["gates"] = {**gates, "paper_primary": bool(all(gates.values()))}
    return summary, assessments


def write_report(
    path: Path,
    summary: Sequence[dict[str, Any]],
    assessments: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    values = {(row["method"], row["metric"]): row for row in summary}
    lines = [
        "# OCR-flattened data-curation benchmark",
        "",
        f"- Condition: `{payload['condition']}`",
        f"- Streams: `{payload['streams']}`; records: `{payload['records']}`",
        f"- Mean OCR character-sequence ratio: `{payload['ocr_character_sequence_ratio']:.4f}`",
        f"- Gold joins in candidate set: `{payload['candidate_gold_recall']:.4f}`",
        "",
        "| Method | Clean yield 90 | Partition F1 | Purity | Completeness | Reconstruction F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        local = [values[(method, metric)] for metric in (
            "clean_unit_yield_90",
            "partition_f1",
            "partition_purity",
            "partition_completeness",
            "record_reconstruction_f1",
        )]
        lines.append(
            f"| `{method}` | {local[0]['mean']:.3f} [{local[0]['ci_low']:.3f}, {local[0]['ci_high']:.3f}] "
            f"| {local[1]['mean']:.3f} | {local[2]['mean']:.3f} | {local[3]['mean']:.3f} "
            f"| {local[4]['mean']:.3f} |"
        )
    clean = assessments["clean_unit_yield_90"]
    partition = assessments["partition_f1"]
    lines.extend(
        [
            "",
            "## Frozen comparisons",
            "",
            f"- RR clean-yield delta: `{clean['rr_delta']:.4f}` "
            f"[`{clean['rr_ci_low']:.4f}`, `{clean['rr_ci_high']:.4f}`]",
            f"- RR clean-yield domain deltas: `{json.dumps(clean['rr_domain_differences'], sort_keys=True)}`",
            f"- Framework partition-F1 delta: `{partition['selection_adjusted_delta']:.4f}` "
            f"[`{partition['ci_low']:.4f}`, `{partition['ci_high']:.4f}`]",
            f"- Framework partition-F1 domain deltas: `{json.dumps(partition['domain_differences'], sort_keys=True)}`",
            "",
            f"- Gates: `{json.dumps(assessments['gates'], sort_keys=True)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--condition", choices=("primary_180dpi", "degraded_110dpi", "degraded_85dpi"), required=True)
    parser.add_argument("--protocol-path", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-path", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "summary.json").exists() and not args.resume:
        raise FileExistsError("completed output exists; pass --resume")
    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    corpus, streams = load_ocr_streams(args.corpus_path)
    if str(corpus["condition"]) != args.condition:
        raise ValueError("corpus condition mismatch")
    expected_streams = 15 if args.phase == "calibration" else 60
    if len(streams) != expected_streams:
        raise ValueError(f"expected {expected_streams} streams, found {len(streams)}")
    calibration = None
    if args.phase == "evaluation":
        if args.calibration_path is None:
            raise ValueError("evaluation requires --calibration-path")
        calibration = json.loads(args.calibration_path.read_text(encoding="utf-8"))
        if calibration["protocol_sha256"] != sha256_json(protocol):
            raise ValueError("calibration protocol mismatch")
        if calibration["condition"] != args.condition:
            raise ValueError("calibration condition mismatch")
    device = resolved_device(args.device)
    preregistration = {
        **protocol,
        "runtime": {
            "phase": args.phase,
            "condition": args.condition,
            "corpus_sha256": sha256_file(args.corpus_path),
            "stream_ids": [stream.stream_id for stream in streams],
            "calibration_sha256": None
            if args.calibration_path is None
            else sha256_file(args.calibration_path),
            "device": device,
            "dtype": args.dtype,
            "bootstrap_samples": args.bootstrap_samples,
        },
    }
    prereg_path = args.output_dir / "preregistration.json"
    if prereg_path.exists():
        if json.loads(prereg_path.read_text(encoding="utf-8")) != preregistration:
            raise ValueError("existing preregistration differs")
    else:
        atomic_json(prereg_path, preregistration)

    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL, revision=CHUNKER_REVISION, local_files_only=args.local_files_only
    )
    embedding_path = args.output_dir / "embedding_scores.json"
    embedding_scores: dict[str, dict[str, float]] = (
        json.loads(embedding_path.read_text(encoding="utf-8")) if embedding_path.exists() else {}
    )
    if len(embedding_scores) < len(streams):
        print("[embed] loading BGE", flush=True)
        embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
        for index, stream in enumerate(streams, start=1):
            if stream.stream_id in embedding_scores:
                continue
            ids, offsets = encode_offsets(tokenizer, stream.text)
            edges, _, _ = stream_candidate_edges(stream.text, offsets, window=24)
            values = embedding_boundary_scores(
                embedder, ids, offsets, stream.text, edges, window=64, batch_size=32
            )
            embedding_scores[stream.stream_id] = {
                str(edge): float(value) for edge, value in values.items()
            }
            atomic_json(embedding_path, embedding_scores)
            print(f"[embed {index}/{len(streams)}] {stream.stream_id}", flush=True)
        del embedder
        clear_memory(device)

    results_path = args.output_dir / "stream_results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    start = time.perf_counter()
    if len(results) < len(streams):
        backend = HFHiddenBackend.load(
            CHUNKER_MODEL,
            revision=CHUNKER_REVISION,
            device=args.device,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
        )
        for index, stream in enumerate(streams, start=1):
            if stream.stream_id in results:
                print(f"[score {index}/{len(streams)}] {stream.stream_id} cached", flush=True)
                continue
            print(f"[score {index}/{len(streams)}] {stream.stream_id}", flush=True)
            scores = {int(edge): float(value) for edge, value in embedding_scores[stream.stream_id].items()}
            results[stream.stream_id] = score_stream(stream, backend, scores, seed=int(protocol["seed"]))
            atomic_json(results_path, results)
            clear_memory(device)
        del backend
        clear_memory(device)

    if args.phase == "calibration":
        penalties, curves = calibrate_penalties(results)
        calibration_payload = {
            "protocol_sha256": sha256_json(protocol),
            "condition": args.condition,
            "penalties": penalties,
            "streams": len(streams),
        }
        atomic_json(args.output_dir / "calibration.json", calibration_payload)
        write_csv(args.output_dir / "calibration_curves.csv", curves)
        rows = materialize_rows(results, penalties)
        write_csv(args.output_dir / "curation_rows.csv", rows)
        atomic_json(results_path, results)
        payload = {
            "phase": args.phase,
            "condition": args.condition,
            "streams": len(streams),
            "records": sum(len(stream.records) for stream in streams),
            "penalties": penalties,
            "seconds": time.perf_counter() - start,
        }
        atomic_json(args.output_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2), flush=True)
        return

    assert calibration is not None
    penalties = {method: float(value) for method, value in calibration["penalties"].items()}
    rows = materialize_rows(results, penalties)
    summary, assessments = summarize(
        rows, samples=args.bootstrap_samples, seed=int(protocol["seed"]) + 1000
    )
    write_csv(args.output_dir / "curation_rows.csv", rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    atomic_json(results_path, results)
    atomic_json(args.output_dir / "assessments.json", assessments)
    source_ocr = [value["ocr"] for value in corpus["streams"]]
    payload = {
        "phase": args.phase,
        "condition": args.condition,
        "streams": len(streams),
        "records": sum(len(stream.records) for stream in streams),
        "ocr_character_sequence_ratio": statistics.fmean(
            float(value["character_sequence_ratio"]) for value in source_ocr
        ),
        "ocr_word_count_ratio": statistics.fmean(
            float(value["ocr_words"]) / float(value["original_words"]) for value in source_ocr
        ),
        "candidate_gold_recall": statistics.fmean(
            float(value["candidate_gold_recall"]) for value in results.values()
        ),
        "gates": assessments["gates"],
        "seconds": time.perf_counter() - start,
    }
    atomic_json(args.output_dir / "summary.json", payload)
    write_report(args.output_dir / "report.md", summary, assessments, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
