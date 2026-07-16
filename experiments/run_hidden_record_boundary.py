"""Hidden-record boundary recovery and retrieval experiment.

Four semantically similar QASPER abstracts are concatenated with ordinary spaces.
The original joins are external ground truth; titles are held out as retrieval
queries.  This tests chunking when document-level separators are unavailable.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from experiments.run_causal_atom_benchmark import fixed_k_segments, percentile_utilities
from experiments.run_cut_damage import stable_hash, write_csv
from experiments.run_native_atom_benchmark import is_word_boundary
from experiments.run_qasper_retrieval import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embedding_boundary_scores,
    encode_offsets,
    full_observables,
    load_embedder,
    nearest_edge,
    reset_nll_damage,
    resolved_device,
    sha256_file,
)
from right_reset_atomizer.hidden import HFHiddenBackend
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


PROTOCOL_PATH = Path("experiments/hidden_record_boundary_protocol_v1.json")
METHODS = (
    "right_reset",
    "observed_token_lr",
    "embedding_boundary",
    "passive_surprisal",
    "sentence_length",
    "fixed_grid",
    "random_seeded",
    "oracle",
)
NON_ORACLE_METHODS = METHODS[:-1]
BOUNDARY_METRICS = (
    "exact_recall",
    "tolerant_recall_8",
    "mean_nearest_distance",
    "candidate_average_precision",
)
RETRIEVAL_METRICS = (
    "title_hit_at_1",
    "record_coverage_at_1",
    "record_precision_at_1",
    "record_f1_at_1",
)


@dataclass(frozen=True)
class Record:
    paper_id: str
    title: str
    text: str
    tokens: int


@dataclass(frozen=True)
class Stream:
    stream_id: str
    records: tuple[Record, ...]
    text: str
    record_char_spans: tuple[tuple[int, int], ...]
    adjacent_similarities: tuple[float, ...]


def normalize_record_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def load_records(path: Path, tokenizer: Any, *, minimum: int = 96, maximum: int = 256) -> list[Record]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[Record] = []
    for paper_id, paper in payload.items():
        title = normalize_record_text(paper.get("title", ""))
        text = normalize_record_text(paper.get("abstract", ""))
        if not title or not text:
            continue
        tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if minimum <= tokens <= maximum:
            records.append(Record(str(paper_id), title, text, int(tokens)))
    return records


def build_stream(stream_id: str, records: Sequence[Record], similarities: Sequence[float]) -> Stream:
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for index, record in enumerate(records):
        if index:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(record.text)
        cursor += len(record.text)
        spans.append((start, cursor))
    return Stream(
        stream_id=stream_id,
        records=tuple(records),
        text="".join(parts),
        record_char_spans=tuple(spans),
        adjacent_similarities=tuple(float(value) for value in similarities),
    )


def group_similar_records(
    records: Sequence[Record],
    embeddings: np.ndarray,
    *,
    stream_count: int,
    records_per_stream: int,
    seed: int,
    split: str,
) -> list[Stream]:
    if len(records) < stream_count * records_per_stream:
        raise ValueError("not enough eligible records")
    values = np.asarray(embeddings, dtype=np.float32)
    if values.shape[0] != len(records):
        raise ValueError("embedding count does not match record count")
    order = sorted(
        range(len(records)),
        key=lambda index: (
            stable_hash(f"hidden-record:{split}:{seed}:{records[index].paper_id}"),
            records[index].paper_id,
        ),
    )
    unused = set(range(len(records)))
    streams: list[Stream] = []
    for stream_index in range(stream_count):
        seed_index = next(index for index in order if index in unused)
        selected = [seed_index]
        unused.remove(seed_index)
        adjacent: list[float] = []
        while len(selected) < records_per_stream:
            previous = selected[-1]
            candidate = max(
                unused,
                key=lambda index: (
                    float(np.dot(values[previous], values[index])),
                    -stable_hash(f"hidden-record-tie:{seed}:{records[index].paper_id}"),
                ),
            )
            adjacent.append(float(np.dot(values[previous], values[candidate])))
            selected.append(candidate)
            unused.remove(candidate)
        streams.append(
            build_stream(
                f"{split}_{stream_index:03d}",
                [records[index] for index in selected],
                adjacent,
            )
        )
    return streams


def stream_candidate_edges(
    text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    window: int,
    grid: int = 8,
) -> tuple[list[int], set[int], set[int]]:
    token_count = len(offsets)
    maximum = token_count - int(window) - 1
    sentence_positions = {
        int(match.end()) for match in re.finditer(r"[.!?][\"')\]}]*?(?=\s|$)", text)
    }
    sentence_edges = {
        edge
        for position in sentence_positions
        if (edge := nearest_edge(offsets, position)) is not None
    }
    grid_edges: set[int] = set()
    for anchor in range(int(grid), token_count, int(grid)):
        local = [
            edge
            for edge in range(max(0, anchor - 4), min(token_count - 1, anchor + 5))
            if is_word_boundary(text, offsets, edge)
        ]
        if local:
            grid_edges.add(min(local, key=lambda edge: (abs((edge + 1) - anchor), edge)))
    valid = sorted(
        edge
        for edge in sentence_edges | grid_edges
        if 0 <= edge <= maximum and is_word_boundary(text, offsets, edge)
    )
    valid_set = set(valid)
    return valid, sentence_edges & valid_set, grid_edges & valid_set


def gold_token_spans(
    offsets: Sequence[tuple[int, int]], record_char_spans: Sequence[tuple[int, int]]
) -> tuple[list[tuple[int, int]], list[int]]:
    token_spans: list[tuple[int, int]] = []
    for char_start, char_end in record_char_spans:
        covered = [
            index
            for index, (start, end) in enumerate(offsets)
            if end > int(char_start) and start < int(char_end)
        ]
        if not covered:
            raise ValueError("record did not map to any tokens")
        token_spans.append((min(covered), max(covered) + 1))
    gold_edges = [end - 1 for _, end in token_spans[:-1]]
    return token_spans, gold_edges


def average_precision(scores: dict[int, float], positives: set[int]) -> float:
    if not positives:
        return float("nan")
    ordered = sorted(scores, key=lambda edge: -float(scores[edge]))
    hits = 0
    rank = 0
    value = 0.0
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        score = float(scores[ordered[cursor]])
        while end < len(ordered) and float(scores[ordered[end]]) == score:
            end += 1
        group_hits = sum(int(edge in positives) for edge in ordered[cursor:end])
        hits += group_hits
        rank = end
        value += (group_hits / len(positives)) * (hits / rank)
        cursor = end
    return float(value)


def boundary_metrics(
    selected: Sequence[int],
    gold: Sequence[int],
    *,
    tolerance: int = 8,
) -> dict[str, float]:
    chosen = set(int(value) for value in selected)
    truth = [int(value) for value in gold]
    if not truth:
        raise ValueError("at least one gold boundary is required")
    distances = [min(abs(edge - cut) for cut in chosen) for edge in truth]
    return {
        "exact_recall": statistics.fmean(float(edge in chosen) for edge in truth),
        "tolerant_recall_8": statistics.fmean(float(distance <= tolerance) for distance in distances),
        "mean_nearest_distance": statistics.fmean(distances),
    }


def segment_scores(
    scores: dict[int, float],
    *,
    token_count: int,
    atom_count: int,
    minimum: int,
    maximum: int,
    length_penalty: float,
) -> list[tuple[int, int]]:
    utilities = percentile_utilities(scores, sorted(scores))
    return fixed_k_segments(
        token_count=token_count,
        utilities=utilities,
        atom_count=atom_count,
        min_tokens=minimum,
        max_tokens=maximum,
        target_tokens=max(1, round(token_count / atom_count)),
        length_penalty=length_penalty,
    )


def fixed_grid_scores(edges: Sequence[int], token_count: int, atom_count: int) -> dict[int, float]:
    anchors = [round(token_count * index / atom_count) - 1 for index in range(1, atom_count)]
    return {int(edge): -float(min(abs(int(edge) - anchor) for anchor in anchors)) for edge in edges}


def passive_surprisal_scores(full_nll: torch.Tensor, edges: Sequence[int], *, horizon: int = 8) -> dict[int, float]:
    output = {}
    for edge in edges:
        end = min(int(full_nll.numel()), int(edge) + int(horizon))
        output[int(edge)] = float(full_nll[int(edge) : end].mean().item())
    return output


def serialize_stream(stream: Stream) -> dict[str, Any]:
    return {
        "stream_id": stream.stream_id,
        "record_ids": [record.paper_id for record in stream.records],
        "titles": [record.title for record in stream.records],
        "record_token_lengths": [record.tokens for record in stream.records],
        "record_char_spans": [list(span) for span in stream.record_char_spans],
        "adjacent_similarities": list(stream.adjacent_similarities),
        "text": stream.text,
    }


def refresh_stored_metrics(result: dict[str, Any]) -> None:
    """Recompute derived metrics from saved selections and edge traces."""

    gold_edges = [int(value) for value in result["gold_edges"]]
    for method in NON_ORACLE_METHODS:
        selected = [int(value) for value in result["methods"][method]["selected_edges"]]
        metrics = boundary_metrics(selected, gold_edges)
        scores = {
            int(row["edge"]): float(row[method])
            for row in result["edge_rows"]
        }
        metrics["candidate_average_precision"] = average_precision(scores, set(gold_edges))
        result["methods"][method]["metrics"] = metrics
    oracle_metrics = boundary_metrics(gold_edges, gold_edges)
    oracle_metrics["candidate_average_precision"] = 1.0
    result["methods"]["oracle"]["metrics"] = oracle_metrics


@torch.no_grad()
def score_stream(
    stream: Stream,
    backend: HFHiddenBackend,
    embedding_scores: dict[int, float],
    *,
    layer: int,
    window: int,
    skip: int,
    minimum: int,
    maximum: int,
    length_penalty: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids, offsets = encode_offsets(backend.tokenizer, stream.text)
    edges, sentence_edges, grid_edges = stream_candidate_edges(stream.text, offsets, window=window)
    gold_spans, gold_edges = gold_token_spans(offsets, stream.record_char_spans)
    full_hidden, full_nll = full_observables(backend, ids, layer=layer)
    eligible = tuple(edge in set(edges) for edge in range(int(ids.numel()) - 1))
    rr_values = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=layer,
            reset_window_tokens=window,
            reset_skip_first=skip,
            reset_batch_size=8,
            require_full_window=True,
            position_mode="preserve",
        ),
        eligible_boundaries=eligible,
    ).strength
    rr_scores = {edge: float(rr_values[edge]) for edge in edges if rr_values[edge] is not None}
    nll_damage = reset_nll_damage(
        backend,
        ids,
        edges,
        full_nll,
        window=window,
        skip=skip,
        batch_size=4,
    )
    rng = random.Random(stable_hash(f"hidden-record-random:{seed}:{stream.stream_id}"))
    atom_count = len(stream.records)
    score_sets = {
        "right_reset": rr_scores,
        "observed_token_lr": {edge: -float(nll_damage[edge]) for edge in edges},
        "embedding_boundary": {edge: float(embedding_scores[edge]) for edge in edges},
        "passive_surprisal": passive_surprisal_scores(full_nll, edges),
        "sentence_length": {edge: float(edge in sentence_edges) for edge in edges},
        "fixed_grid": fixed_grid_scores(edges, int(ids.numel()), atom_count),
        "random_seeded": {edge: rng.random() for edge in edges},
    }
    methods: dict[str, Any] = {}
    boundary_rows: list[dict[str, Any]] = []
    for method, scores in score_sets.items():
        spans = segment_scores(
            scores,
            token_count=int(ids.numel()),
            atom_count=atom_count,
            minimum=minimum,
            maximum=maximum,
            length_penalty=length_penalty,
        )
        selected = [end - 1 for _, end in spans[:-1]]
        local_metrics = boundary_metrics(selected, gold_edges)
        local_metrics["candidate_average_precision"] = average_precision(scores, set(gold_edges))
        methods[method] = {
            "spans": [list(span) for span in spans],
            "selected_edges": selected,
            "metrics": local_metrics,
        }
        boundary_rows.append({"stream_id": stream.stream_id, "method": method, **local_metrics})
    oracle_metrics = boundary_metrics(gold_edges, gold_edges)
    oracle_metrics["candidate_average_precision"] = 1.0
    methods["oracle"] = {
        "spans": [list(span) for span in gold_spans],
        "selected_edges": gold_edges,
        "metrics": oracle_metrics,
    }
    boundary_rows.append({"stream_id": stream.stream_id, "method": "oracle", **oracle_metrics})
    edge_rows = [
        {
            "edge": edge,
            "is_gold": edge in set(gold_edges),
            "is_sentence": edge in sentence_edges,
            "is_grid": edge in grid_edges,
            **{method: float(scores[edge]) for method, scores in score_sets.items()},
        }
        for edge in edges
    ]
    result = {
        "stream_id": stream.stream_id,
        "tokens": int(ids.numel()),
        "record_ids": [record.paper_id for record in stream.records],
        "titles": [record.title for record in stream.records],
        "record_spans": [list(span) for span in gold_spans],
        "gold_edges": gold_edges,
        "candidate_edges": len(edges),
        "adjacent_similarities": list(stream.adjacent_similarities),
        "methods": methods,
        "edge_rows": edge_rows,
    }
    return result, boundary_rows


def token_chunks(text: str, offsets: Sequence[tuple[int, int]], spans: Sequence[Sequence[int]]) -> list[str]:
    return [
        text[int(offsets[int(start)][0]) : int(offsets[int(end) - 1][1])]
        for start, end in spans
    ]


def overlap_size(left: Sequence[int], right: Sequence[int]) -> int:
    return max(0, min(int(left[1]), int(right[1])) - max(int(left[0]), int(right[0])))


def evaluate_retrieval(
    streams: Sequence[Stream],
    results: dict[str, dict[str, Any]],
    tokenizer: Any,
    embedder: SentenceTransformer,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stream in streams:
        local = results[stream.stream_id]
        _, offsets = encode_offsets(tokenizer, stream.text)
        query_embeddings = embedder.encode(
            list(local["titles"]),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        for method in METHODS:
            spans = local["methods"][method]["spans"]
            chunks = token_chunks(stream.text, offsets, spans)
            chunk_embeddings = embedder.encode(
                chunks,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            similarities = np.asarray(query_embeddings) @ np.asarray(chunk_embeddings).T
            for record_index, gold_span in enumerate(local["record_spans"]):
                retrieved = int(np.argmax(similarities[record_index]))
                predicted_span = spans[retrieved]
                overlap = overlap_size(gold_span, predicted_span)
                gold_length = int(gold_span[1]) - int(gold_span[0])
                predicted_length = int(predicted_span[1]) - int(predicted_span[0])
                coverage = overlap / gold_length
                precision = overlap / predicted_length
                f1 = 0.0 if coverage + precision == 0.0 else 2.0 * coverage * precision / (coverage + precision)
                best_overlap = max(overlap_size(gold_span, span) for span in spans)
                rows.append(
                    {
                        "stream_id": stream.stream_id,
                        "record_index": record_index,
                        "paper_id": local["record_ids"][record_index],
                        "method": method,
                        "title_hit_at_1": float(overlap == best_overlap and overlap > 0),
                        "record_coverage_at_1": float(coverage),
                        "record_precision_at_1": float(precision),
                        "record_f1_at_1": float(f1),
                    }
                )
    return rows


def clustered_summary(
    boundary_rows: Sequence[dict[str, Any]],
    retrieval_rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stream_ids = sorted({str(row["stream_id"]) for row in boundary_rows})
    rng = np.random.default_rng(seed)
    sampled_streams = [
        rng.choice(stream_ids, size=len(stream_ids), replace=True).tolist()
        for _ in range(int(samples))
    ]
    combined = {
        "boundary": (list(boundary_rows), BOUNDARY_METRICS),
        "retrieval": (list(retrieval_rows), RETRIEVAL_METRICS),
    }
    summary: list[dict[str, Any]] = []
    pairwise: list[dict[str, Any]] = []
    for family, (rows, metrics) in combined.items():
        by_stream = {
            stream_id: [row for row in rows if row["stream_id"] == stream_id]
            for stream_id in stream_ids
        }
        for method in METHODS:
            method_rows = [row for row in rows if row["method"] == method]
            for metric in metrics:
                point = statistics.fmean(float(row[metric]) for row in method_rows)
                replicates = [
                    statistics.fmean(
                        float(row[metric])
                        for stream_id in sampled
                        for row in by_stream[str(stream_id)]
                        if row["method"] == method
                    )
                    for sampled in sampled_streams
                ]
                summary.append(
                    {
                        "family": family,
                        "method": method,
                        "metric": metric,
                        "mean": point,
                        "ci_low": float(np.quantile(replicates, 0.025)),
                        "ci_high": float(np.quantile(replicates, 0.975)),
                        "streams": len(stream_ids),
                    }
                )
        for comparator in NON_ORACLE_METHODS:
            if comparator == "right_reset":
                continue
            for metric in metrics:
                rr_point = statistics.fmean(float(row[metric]) for row in rows if row["method"] == "right_reset")
                other_point = statistics.fmean(float(row[metric]) for row in rows if row["method"] == comparator)
                differences = [
                    statistics.fmean(
                        float(row[metric])
                        for stream_id in sampled
                        for row in by_stream[str(stream_id)]
                        if row["method"] == "right_reset"
                    )
                    - statistics.fmean(
                        float(row[metric])
                        for stream_id in sampled
                        for row in by_stream[str(stream_id)]
                        if row["method"] == comparator
                    )
                    for sampled in sampled_streams
                ]
                pairwise.append(
                    {
                        "family": family,
                        "metric": metric,
                        "comparator": comparator,
                        "rr_minus_comparator": rr_point - other_point,
                        "ci_low": float(np.quantile(differences, 0.025)),
                        "ci_high": float(np.quantile(differences, 0.975)),
                    }
                )
    return summary, pairwise


def write_report(path: Path, summary: Sequence[dict[str, Any]], payload: dict[str, Any]) -> None:
    def rows_for(family: str, metric: str) -> list[dict[str, Any]]:
        return sorted(
            [row for row in summary if row["family"] == family and row["metric"] == metric],
            key=lambda row: float(row["mean"]),
            reverse=metric != "mean_nearest_distance",
        )

    lines = [
        "# Hidden-record boundary experiment",
        "",
        "Four semantically similar QASPER abstracts were concatenated with one ordinary space. Titles and record markers were hidden from every chunker; original joins are external ground truth.",
        "",
        f"- Phase: `{payload['phase']}`",
        f"- Streams: `{payload['streams']}` ({payload['records']} records)",
        f"- Mean adjacent BGE cosine similarity: `{payload['mean_adjacent_similarity']:.4f}`",
        f"- Mean candidate edges per stream: `{payload['mean_candidate_edges']:.1f}`",
        f"- Gold joins present in the shared candidate set: `{payload['candidate_ceiling']:.3f}`",
        "",
        "## Boundary recovery",
        "",
        "| Method | Exact recall | Recall within 8 tokens | Mean distance | Candidate AP |",
        "|---|---:|---:|---:|---:|",
    ]
    keyed = {
        (row["method"], row["metric"]): row
        for row in summary
        if row["family"] == "boundary"
    }
    for method in METHODS:
        exact = keyed[(method, "exact_recall")]
        tolerant = keyed[(method, "tolerant_recall_8")]
        distance = keyed[(method, "mean_nearest_distance")]
        ap = keyed[(method, "candidate_average_precision")]
        lines.append(
            f"| `{method}` | {exact['mean']:.3f} [{exact['ci_low']:.3f}, {exact['ci_high']:.3f}] "
            f"| {tolerant['mean']:.3f} [{tolerant['ci_low']:.3f}, {tolerant['ci_high']:.3f}] "
            f"| {distance['mean']:.2f} | {ap['mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Held-out-title retrieval",
            "",
            "Each original title queried the four predicted chunks. Coverage and precision are measured against the title's source abstract.",
            "",
            "| Method | Hit@1 | Coverage@1 | Precision@1 | F1@1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    keyed = {
        (row["method"], row["metric"]): row
        for row in summary
        if row["family"] == "retrieval"
    }
    for method in METHODS:
        lines.append(
            f"| `{method}` | {keyed[(method, 'title_hit_at_1')]['mean']:.3f} "
            f"| {keyed[(method, 'record_coverage_at_1')]['mean']:.3f} "
            f"| {keyed[(method, 'record_precision_at_1')]['mean']:.3f} "
            f"| {keyed[(method, 'record_f1_at_1')]['mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- The number of hidden records is supplied to every method; this is boundary localization, not automatic chunk-count selection.",
            "- Abstract joins are real independent-record boundaries, but the separator removal is controlled rather than naturally occurring corruption.",
            "- The embedding model is used to make adjacent records semantically similar, making embedding discontinuity a deliberately strong but potentially conservative baseline.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "evaluation"), default="pilot")
    parser.add_argument("--data-dir", type=Path, default=Path("data/qasper_v03"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/hidden_record_boundary_v1"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def clear_memory(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def main() -> None:
    args = parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    split = "train" if args.phase == "pilot" else "dev"
    stream_count = 8 if args.phase == "pilot" else 30
    data_path = args.data_dir / f"qasper-{split}-v0.3.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    if summary_path.exists() and not args.resume:
        raise FileExistsError("completed output exists; pass --resume to reuse it")
    device = resolved_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        local_files_only=args.local_files_only,
    )
    records = load_records(data_path, tokenizer)

    print(f"[group] embedding {len(records)} eligible records", flush=True)
    embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
    record_embeddings = embedder.encode(
        [record.text for record in records],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    streams = group_similar_records(
        records,
        record_embeddings,
        stream_count=stream_count,
        records_per_stream=4,
        seed=args.seed,
        split=split,
    )
    stream_metadata = [serialize_stream(stream) for stream in streams]
    preregistration = {
        **protocol,
        "runtime": {
            "phase": args.phase,
            "data_file": str(data_path),
            "data_sha256": sha256_file(data_path),
            "stream_ids": [stream.stream_id for stream in streams],
            "record_ids": [[record.paper_id for record in stream.records] for stream in streams],
            "device": device,
            "dtype": args.dtype,
            "seed": args.seed,
            "bootstrap_samples": args.bootstrap_samples,
        },
    }
    prereg_path = args.output_dir / "preregistration.json"
    if prereg_path.exists():
        if json.loads(prereg_path.read_text(encoding="utf-8")) != preregistration:
            raise ValueError("existing preregistration differs from requested run")
    else:
        prereg_path.write_text(json.dumps(preregistration, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (args.output_dir / "streams.json").write_text(
            json.dumps(stream_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    embedding_scores_by_stream: dict[str, dict[int, float]] = {}
    for stream in streams:
        ids, offsets = encode_offsets(tokenizer, stream.text)
        edges, _, _ = stream_candidate_edges(stream.text, offsets, window=24)
        embedding_scores_by_stream[stream.stream_id] = embedding_boundary_scores(
            embedder,
            ids,
            offsets,
            stream.text,
            edges,
            window=64,
            batch_size=32,
        )
    del embedder, record_embeddings
    clear_memory(device)

    results_path = args.output_dir / "stream_results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    for value in results.values():
        refresh_stored_metrics(value)
    if results:
        results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    boundary_rows: list[dict[str, Any]] = []
    for value in results.values():
        for method in METHODS:
            boundary_rows.append(
                {"stream_id": value["stream_id"], "method": method, **value["methods"][method]["metrics"]}
            )
    start_time = time.perf_counter()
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
            result, rows = score_stream(
                stream,
                backend,
                embedding_scores_by_stream[stream.stream_id],
                layer=27,
                window=24,
                skip=1,
                minimum=64,
                maximum=384,
                length_penalty=0.05,
                seed=args.seed,
            )
            results[stream.stream_id] = result
            boundary_rows.extend(rows)
            results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            clear_memory(device)
        del backend
        clear_memory(device)

    print("[retrieve] embedding titles and predicted chunks", flush=True)
    embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
    retrieval_rows = evaluate_retrieval(streams, results, tokenizer, embedder)
    del embedder
    clear_memory(device)
    summary, pairwise = clustered_summary(
        boundary_rows,
        retrieval_rows,
        samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    write_csv(args.output_dir / "boundary_rows.csv", boundary_rows)
    write_csv(args.output_dir / "retrieval_rows.csv", retrieval_rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    write_csv(args.output_dir / "pairwise_comparisons.csv", pairwise)
    payload = {
        "phase": args.phase,
        "streams": len(streams),
        "records": sum(len(stream.records) for stream in streams),
        "methods": list(METHODS),
        "mean_adjacent_similarity": statistics.fmean(
            value for stream in streams for value in stream.adjacent_similarities
        ),
        "mean_candidate_edges": statistics.fmean(float(value["candidate_edges"]) for value in results.values()),
        "candidate_ceiling": statistics.fmean(
            float(
                edge in {int(row["edge"]) for row in value["edge_rows"]}
            )
            for value in results.values()
            for edge in value["gold_edges"]
        ),
        "seconds": time.perf_counter() - start_time,
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.output_dir / "report.md", summary, payload)
    print(json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
