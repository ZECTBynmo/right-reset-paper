"""Frozen extensions to the OCR-flattened record-recovery benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import gc
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from experiments.run_causal_atom_benchmark import attention_isolation_scores
from experiments.run_cut_damage import stable_hash, write_csv
from experiments.run_hidden_record_boundary import passive_surprisal_scores, stream_candidate_edges
from experiments.run_ocr_curation_benchmark import (
    atomic_json,
    clear_memory,
    load_ocr_streams,
    partition_metrics,
)
from experiments.run_open_record_benchmark import (
    PENALTY_GRID,
    Stream,
    boundary_f1,
    fixed_segments,
    gold_partition,
    open_segments,
    reconstruction_f1,
    sentence_segments,
    sha256_json,
)
from experiments.run_qasper_retrieval import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embedding_boundary_scores,
    encode_offsets,
    full_observables,
    load_embedder,
    reset_nll_damage,
    resolved_device,
    sha256_file,
)
from right_reset_atomizer.hidden import HFHiddenBackend
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


PROTOCOL_PATH = Path("experiments/ocr_curation_extension_protocol_v1.json")
LAYER = 27
WINDOW = 24
SKIP = 1
METHODS = (
    "right_reset",
    "observed_token_lr",
    "residual_jump",
    "local_hidden_distance",
    "attention_isolation",
    "embedding_boundary",
    "passive_surprisal",
    "sentence_192",
    "fixed_192",
    "random_seeded",
    "candidate_gold_oracle",
)
SCORED_METHODS = (
    "right_reset",
    "observed_token_lr",
    "residual_jump",
    "local_hidden_distance",
    "attention_isolation",
    "embedding_boundary",
    "passive_surprisal",
    "random_seeded",
)
ADAPTIVE_METHODS = (
    "right_reset",
    "observed_token_lr",
    "residual_jump",
    "local_hidden_distance",
    "attention_isolation",
    "embedding_boundary",
    "passive_surprisal",
    "random_seeded",
)
PASSIVE_QWEN = ("residual_jump", "local_hidden_distance", "attention_isolation")
CONVENTIONAL = (
    "residual_jump",
    "local_hidden_distance",
    "attention_isolation",
    "embedding_boundary",
    "passive_surprisal",
    "sentence_192",
    "fixed_192",
)
CURATION_METRICS = (
    "clean_unit_yield_90",
    "partition_f1",
    "partition_purity",
    "partition_completeness",
    "clean_unit_yield_80",
    "record_reconstruction_f1",
    "exact_f1",
    "tolerant_f1_8",
    "predicted_chunks",
    "count_mae",
    "count_signed_bias",
)
PRIMARY_METRICS = ("clean_unit_yield_90", "partition_f1")


def cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(left, right, dim=0)).item())


def passive_hidden_scores(
    hidden: torch.Tensor, edges: Sequence[int], *, window: int = WINDOW
) -> dict[str, dict[int, float]]:
    if hidden.dim() == 3:
        hidden = hidden[0]
    if hidden.dim() != 2:
        raise ValueError("hidden states must have shape [tokens, features]")
    token_count = int(hidden.shape[0])
    output = {"residual_jump": {}, "local_hidden_distance": {}}
    for raw_edge in edges:
        edge = int(raw_edge)
        boundary = edge + 1
        if not 0 <= edge < token_count - 1:
            raise ValueError(f"edge {edge} is outside {token_count} tokens")
        left = hidden[max(0, boundary - int(window)) : boundary].mean(dim=0)
        right = hidden[boundary : min(token_count, boundary + int(window))].mean(dim=0)
        output["residual_jump"][edge] = cosine_distance(hidden[edge], hidden[edge + 1])
        output["local_hidden_distance"][edge] = cosine_distance(left, right)
    return output


def same_qwen_passive_scores(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
) -> dict[str, dict[int, float]]:
    hidden = backend.hidden_for_ids(ids, layer=LAYER)
    passive = passive_hidden_scores(hidden, edges)
    del hidden
    passive["attention_isolation"] = attention_isolation_scores(
        backend,
        ids,
        edges,
        layer=LAYER,
        window=WINDOW,
        skip=SKIP,
    )
    return passive


def serialize_scores(values: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    return {
        method: {str(edge): float(value) for edge, value in scores.items()}
        for method, scores in values.items()
    }


def extend_existing_result(
    stream: Stream,
    existing: dict[str, Any],
    backend: HFHiddenBackend,
) -> dict[str, Any]:
    ids, offsets = encode_offsets(backend.tokenizer, stream.text)
    edges, _, _ = stream_candidate_edges(stream.text, offsets, window=WINDOW)
    expected = {int(edge) for edge in existing["scores"]["right_reset"]}
    if int(existing["tokens"]) != int(ids.numel()) or expected != set(edges):
        raise ValueError(f"v2 score alignment changed for {stream.stream_id}")
    output = copy.deepcopy(existing)
    output.pop("methods", None)
    output["scores"].update(serialize_scores(same_qwen_passive_scores(backend, ids, edges)))
    return output


@torch.no_grad()
def score_flattened_original(
    stream: Stream,
    backend: HFHiddenBackend,
    precomputed_embedding_scores: dict[int, float],
    *,
    seed: int,
) -> dict[str, Any]:
    ids, offsets = encode_offsets(backend.tokenizer, stream.text)
    edges, sentence_edges, grid_edges = stream_candidate_edges(stream.text, offsets, window=WINDOW)
    gold_spans, gold_edges = gold_partition(offsets, stream.record_char_spans)
    full_hidden, full_nll = full_observables(backend, ids, layer=LAYER)
    eligible = tuple(edge in set(edges) for edge in range(int(ids.numel()) - 1))
    rr = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=LAYER,
            reset_window_tokens=WINDOW,
            reset_skip_first=SKIP,
            reset_batch_size=8,
            require_full_window=True,
            position_mode="preserve",
        ),
        eligible_boundaries=eligible,
    ).strength
    nll_damage = reset_nll_damage(
        backend, ids, edges, full_nll, window=WINDOW, skip=SKIP, batch_size=4
    )
    passive = passive_hidden_scores(full_hidden, edges)
    passive["attention_isolation"] = attention_isolation_scores(
        backend,
        ids,
        edges,
        layer=LAYER,
        window=WINDOW,
        skip=SKIP,
    )
    rng = random.Random(stable_hash(f"open-record-random:{seed}:{stream.stream_id}"))
    score_sets = {
        "right_reset": {edge: float(rr[edge]) for edge in edges if rr[edge] is not None},
        "observed_token_lr": {edge: -float(nll_damage[edge]) for edge in edges},
        **passive,
        "embedding_boundary": {
            edge: float(precomputed_embedding_scores[edge]) for edge in edges
        },
        "passive_surprisal": passive_surprisal_scores(full_nll, edges),
        "random_seeded": {edge: rng.random() for edge in edges},
    }
    del full_hidden, full_nll
    candidate_set = set(edges)
    return {
        "domain": stream.domain,
        "stream_id": stream.stream_id,
        "tokens": int(ids.numel()),
        "record_ids": [record.record_id for record in stream.records],
        "gold_spans": [list(span) for span in gold_spans],
        "gold_edges": gold_edges,
        "candidate_edges": len(edges),
        "candidate_gold_recall": statistics.fmean(
            float(edge in candidate_set) for edge in gold_edges
        ),
        "adjacent_similarities": list(stream.adjacent_similarities),
        "scores": serialize_scores(score_sets),
        "sentence_edges": sorted(sentence_edges),
        "grid_edges": sorted(grid_edges),
    }


def candidate_gold_oracle_spans(
    result: dict[str, Any], *, minimum: int = 48, maximum: int = 384
) -> list[tuple[int, int]]:
    """Match ordered candidate cuts to ordered gold joins under hard lengths."""

    token_count = int(result["tokens"])
    gold_edges = [int(value) for value in result["gold_edges"]]
    candidates = sorted(int(edge) + 1 for edge in result["scores"]["right_reset"])
    if not gold_edges:
        if minimum <= token_count <= maximum:
            return [(0, token_count)]
        raise ValueError("one-record oracle is infeasible under hard lengths")
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for gold_edge in gold_edges:
        next_states: dict[int, tuple[float, tuple[int, ...]]] = {}
        for end in candidates:
            best: tuple[float, tuple[int, ...]] | None = None
            for start, (cost, path) in states.items():
                if not minimum <= end - start <= maximum:
                    continue
                candidate = (cost + abs((end - 1) - gold_edge), path + (end,))
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                next_states[end] = best
        states = next_states
        if not states:
            raise ValueError("candidate oracle has no feasible partial segmentation")
    feasible = [
        (cost, path)
        for end, (cost, path) in states.items()
        if minimum <= token_count - end <= maximum
    ]
    if not feasible:
        raise ValueError("candidate oracle has no feasible final segment")
    _, endpoints = min(feasible)
    ends = list(endpoints) + [token_count]
    starts = [0] + ends[:-1]
    return list(zip(starts, ends))


def method_spans(result: dict[str, Any], method: str, penalty: float) -> list[tuple[int, int]]:
    if method == "candidate_gold_oracle":
        return candidate_gold_oracle_spans(result)
    if method == "fixed_192":
        return fixed_segments(int(result["tokens"]))
    if method == "sentence_192":
        fallback = [int(edge) for edge in result["scores"]["right_reset"]]
        return sentence_segments(int(result["tokens"]), result["sentence_edges"], fallback)
    scores = {int(edge): float(value) for edge, value in result["scores"][method].items()}
    return open_segments(scores, token_count=int(result["tokens"]), cut_penalty=float(penalty))


def curation_metrics(result: dict[str, Any], spans: Sequence[Sequence[int]]) -> dict[str, float]:
    gold_spans = result["gold_spans"]
    selected = [int(end) - 1 for _, end in spans[:-1]]
    gold_edges = [int(value) for value in result["gold_edges"]]
    count_delta = len(spans) - len(gold_spans)
    return {
        **partition_metrics(spans, gold_spans, 0.90),
        "clean_unit_yield_80": partition_metrics(spans, gold_spans, 0.80)[
            "clean_unit_yield_80"
        ],
        "record_reconstruction_f1": reconstruction_f1(spans, gold_spans),
        "exact_f1": boundary_f1(selected, gold_edges, 0),
        "tolerant_f1_8": boundary_f1(selected, gold_edges, 8),
        "predicted_chunks": float(len(spans)),
        "count_mae": float(abs(count_delta)),
        "count_signed_bias": float(count_delta),
    }


def calibrate_penalties(
    results: dict[str, dict[str, Any]],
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
                "count_mae": statistics.fmean(value["count_mae"] for value in metrics),
            }
            curves.append({"method": method, "penalty": float(penalty), **values})
            candidates.append(
                (
                    values["clean_unit_yield_90"],
                    values["partition_f1"],
                    -values["count_mae"],
                    float(penalty),
                )
            )
        penalties[method] = max(candidates)[3]
    for method in ("sentence_192", "fixed_192", "candidate_gold_oracle"):
        penalties[method] = 0.0
    return penalties, curves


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
                    "mean_adjacent_similarity": statistics.fmean(
                        float(value) for value in result["adjacent_similarities"]
                    ),
                    **metrics,
                }
            )
    return rows


def row_index(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        output[str(row["domain"])][str(row["stream_id"])][str(row["method"])] = row
    return output


def stratified_selections(
    values: dict[str, dict[str, Any]], *, samples: int, seed: int
) -> list[list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    ids = {domain: sorted(streams) for domain, streams in values.items()}
    return [
        [
            (domain, str(stream_id))
            for domain, stream_ids in ids.items()
            for stream_id in rng.choice(stream_ids, size=len(stream_ids), replace=True)
        ]
        for _ in range(int(samples))
    ]


def quantile_interval(values: Sequence[float]) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize_results(
    rows: Sequence[dict[str, Any]], *, samples: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    indexed = row_index(rows)
    all_ids = [
        (domain, stream_id) for domain, streams in indexed.items() for stream_id in streams
    ]
    summary: list[dict[str, Any]] = []
    domain_summary: list[dict[str, Any]] = []
    pairwise: dict[str, Any] = {}
    for metric_index, metric in enumerate(CURATION_METRICS):
        selections = stratified_selections(indexed, samples=samples, seed=seed + metric_index)

        def mean(method: str, selection: Sequence[tuple[str, str]]) -> float:
            return statistics.fmean(
                float(indexed[domain][stream_id][method][metric])
                for domain, stream_id in selection
            )

        for method in METHODS:
            point = mean(method, all_ids)
            low, high = quantile_interval([mean(method, selection) for selection in selections])
            summary.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean": point,
                    "ci_low": low,
                    "ci_high": high,
                    "streams": len(all_ids),
                }
            )
            for domain, streams in indexed.items():
                local_ids = sorted(streams)
                local_point = statistics.fmean(
                    float(streams[stream_id][method][metric]) for stream_id in local_ids
                )
                rng = np.random.default_rng(
                    seed + 1000 + metric_index * 100 + METHODS.index(method) * 10
                )
                replicates = [
                    statistics.fmean(
                        float(streams[str(stream_id)][method][metric])
                        for stream_id in rng.choice(local_ids, size=len(local_ids), replace=True)
                    )
                    for _ in range(int(samples))
                ]
                local_low, local_high = quantile_interval(replicates)
                domain_summary.append(
                    {
                        "domain": domain,
                        "method": method,
                        "metric": metric,
                        "mean": local_point,
                        "ci_low": local_low,
                        "ci_high": local_high,
                        "streams": len(local_ids),
                    }
                )
        if metric not in PRIMARY_METRICS:
            continue
        comparisons = ("observed_token_lr", *PASSIVE_QWEN, "embedding_boundary")
        pairwise[metric] = {}
        for comparison in comparisons:
            point = mean("right_reset", all_ids) - mean(comparison, all_ids)
            replicates = [
                mean("right_reset", selection) - mean(comparison, selection)
                for selection in selections
            ]
            low, high = quantile_interval(replicates)
            domains = {}
            for domain, streams in indexed.items():
                local_ids = sorted(streams)
                local_deltas = [
                    float(streams[stream_id]["right_reset"][metric])
                    - float(streams[stream_id][comparison][metric])
                    for stream_id in local_ids
                ]
                rng = np.random.default_rng(
                    seed + 5000 + metric_index * 100 + comparisons.index(comparison) * 10
                )
                local_reps = [
                    statistics.fmean(
                        local_deltas[int(index)]
                        for index in rng.choice(
                            len(local_deltas), size=len(local_deltas), replace=True
                        )
                    )
                    for _ in range(int(samples))
                ]
                domain_low, domain_high = quantile_interval(local_reps)
                domains[domain] = {
                    "delta": statistics.fmean(local_deltas),
                    "ci_low": domain_low,
                    "ci_high": domain_high,
                }
            pairwise[metric][f"right_reset_minus_{comparison}"] = {
                "delta": point,
                "ci_low": low,
                "ci_high": high,
                "domains": domains,
            }
    return summary, domain_summary, pairwise


def fixed_effect_slope(points: Sequence[dict[str, Any]]) -> float:
    numerator = 0.0
    denominator = 0.0
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        grouped[str(point["domain"])].append(point)
    for local in grouped.values():
        mean_x = statistics.fmean(float(point["similarity"]) for point in local)
        mean_y = statistics.fmean(float(point["delta"]) for point in local)
        for point in local:
            x = float(point["similarity"]) - mean_x
            y = float(point["delta"]) - mean_y
            numerator += x * y
            denominator += x * x
    return numerator / denominator if denominator else 0.0


def stratified_point_sample(
    points: Sequence[dict[str, Any]], rng: np.random.Generator
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        grouped[str(point["domain"])].append(point)
    return [
        local[int(index)]
        for local in grouped.values()
        for index in rng.choice(len(local), size=len(local), replace=True)
    ]


def similarity_analysis(
    rows: Sequence[dict[str, Any]], output_dir: Path, *, samples: int, seed: int
) -> dict[str, Any]:
    indexed = row_index(rows)
    metrics: dict[str, Any] = {}
    point_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    for metric_index, metric in enumerate(PRIMARY_METRICS):
        method_means = {
            method: statistics.fmean(
                float(methods[method][metric])
                for streams in indexed.values()
                for methods in streams.values()
            )
            for method in CONVENTIONAL
        }
        baseline = max(method_means, key=method_means.get)
        points = []
        for domain, streams in indexed.items():
            for stream_id, methods in streams.items():
                point = {
                    "metric": metric,
                    "domain": domain,
                    "stream_id": stream_id,
                    "similarity": float(methods["right_reset"]["mean_adjacent_similarity"]),
                    "baseline": baseline,
                    "delta": float(methods["right_reset"][metric])
                    - float(methods[baseline][metric]),
                }
                points.append(point)
                point_rows.append(point)
        rng = np.random.default_rng(seed + metric_index * 100)
        slopes = [
            fixed_effect_slope(stratified_point_sample(points, rng))
            for _ in range(int(samples))
        ]
        slope_low, slope_high = quantile_interval(slopes)
        ordered = sorted(points, key=lambda value: (float(value["similarity"]), value["stream_id"]))
        bins = np.array_split(np.arange(len(ordered)), 3)
        local_bins = []
        for bin_index, indices in enumerate(bins, start=1):
            local = [ordered[int(index)] for index in indices]
            local_rng = np.random.default_rng(seed + metric_index * 100 + bin_index)
            replicates = [
                statistics.fmean(
                    float(point["delta"])
                    for point in stratified_point_sample(local, local_rng)
                )
                for _ in range(int(samples))
            ]
            low, high = quantile_interval(replicates)
            row = {
                "metric": metric,
                "bin": bin_index,
                "streams": len(local),
                "similarity_mean": statistics.fmean(
                    float(point["similarity"]) for point in local
                ),
                "similarity_min": min(float(point["similarity"]) for point in local),
                "similarity_max": max(float(point["similarity"]) for point in local),
                "delta_mean": statistics.fmean(float(point["delta"]) for point in local),
                "ci_low": low,
                "ci_high": high,
                "baseline": baseline,
            }
            bin_rows.append(row)
            local_bins.append(row)
        metrics[metric] = {
            "baseline": baseline,
            "baseline_method_means": method_means,
            "domain_fixed_effect_slope": fixed_effect_slope(points),
            "slope_ci_low": slope_low,
            "slope_ci_high": slope_high,
            "bins": local_bins,
        }
    write_csv(output_dir / "similarity_points.csv", point_rows)
    write_csv(output_dir / "similarity_bins.csv", bin_rows)
    atomic_json(output_dir / "similarity_analysis.json", metrics)
    plot_similarity(point_rows, bin_rows, output_dir / "similarity_analysis.svg")
    return metrics


def plot_similarity(
    point_rows: Sequence[dict[str, Any]],
    bin_rows: Sequence[dict[str, Any]],
    path: Path,
) -> None:
    colors = {"scifact": "#2563eb", "nfcorpus": "#059669", "fiqa": "#d97706"}
    width, height = 1120, 480
    panel_width, panel_height = 500, 320
    panel_lefts = (70, 610)
    top = 48
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111827}.tick{font-size:11px}.label{font-size:13px}.title{font-size:16px;font-weight:600}</style>',
    ]
    for panel, metric in enumerate(PRIMARY_METRICS):
        local = [row for row in point_rows if row["metric"] == metric]
        bins = [row for row in bin_rows if row["metric"] == metric]
        x_values = [float(row["similarity"]) for row in local]
        y_values = [float(row["delta"]) for row in local]
        y_values.extend(float(row[key]) for row in bins for key in ("ci_low", "ci_high"))
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(min(y_values), 0.0), max(max(y_values), 0.0)
        x_pad = max(0.01, 0.06 * (x_max - x_min))
        y_pad = max(0.01, 0.08 * (y_max - y_min))
        x_min, x_max = x_min - x_pad, x_max + x_pad
        y_min, y_max = y_min - y_pad, y_max + y_pad
        left = panel_lefts[panel]

        def sx(value: float) -> float:
            return left + panel_width * (value - x_min) / (x_max - x_min)

        def sy(value: float) -> float:
            return top + panel_height * (y_max - value) / (y_max - y_min)

        elements.append(
            f'<text class="title" x="{left + panel_width / 2:.1f}" y="24" text-anchor="middle">'
            + ("Clean-unit yield" if metric == "clean_unit_yield_90" else "Partition F1")
            + "</text>"
        )
        elements.append(
            f'<line x1="{left}" y1="{top + panel_height}" x2="{left + panel_width}" y2="{top + panel_height}" stroke="#374151"/>'
        )
        elements.append(
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + panel_height}" stroke="#374151"/>'
        )
        zero_y = sy(0.0)
        elements.append(
            f'<line x1="{left}" y1="{zero_y:.1f}" x2="{left + panel_width}" y2="{zero_y:.1f}" stroke="#9ca3af" stroke-dasharray="4 3"/>'
        )
        for index in range(5):
            x = x_min + index * (x_max - x_min) / 4
            px = sx(x)
            elements.append(
                f'<line x1="{px:.1f}" y1="{top + panel_height}" x2="{px:.1f}" y2="{top + panel_height + 5}" stroke="#374151"/>'
            )
            elements.append(
                f'<text class="tick" x="{px:.1f}" y="{top + panel_height + 19}" text-anchor="middle">{x:.2f}</text>'
            )
            y = y_min + index * (y_max - y_min) / 4
            py = sy(y)
            elements.append(
                f'<line x1="{left - 5}" y1="{py:.1f}" x2="{left}" y2="{py:.1f}" stroke="#374151"/>'
            )
            elements.append(
                f'<text class="tick" x="{left - 9}" y="{py + 4:.1f}" text-anchor="end">{y:.2f}</text>'
            )
        for row in local:
            elements.append(
                f'<circle cx="{sx(float(row["similarity"])):.1f}" cy="{sy(float(row["delta"])):.1f}" r="3.5" fill="{colors[str(row["domain"])]}" fill-opacity="0.55"/>'
            )
        for row in bins:
            x = sx(float(row["similarity_mean"]))
            center = sy(float(row["delta_mean"]))
            low = sy(float(row["ci_low"]))
            high = sy(float(row["ci_high"]))
            elements.extend(
                [
                    f'<line x1="{x:.1f}" y1="{high:.1f}" x2="{x:.1f}" y2="{low:.1f}" stroke="black" stroke-width="2"/>',
                    f'<line x1="{x - 5:.1f}" y1="{high:.1f}" x2="{x + 5:.1f}" y2="{high:.1f}" stroke="black" stroke-width="2"/>',
                    f'<line x1="{x - 5:.1f}" y1="{low:.1f}" x2="{x + 5:.1f}" y2="{low:.1f}" stroke="black" stroke-width="2"/>',
                    f'<circle cx="{x:.1f}" cy="{center:.1f}" r="5" fill="black"/>',
                ]
            )
        elements.append(
            f'<text class="label" x="{left + panel_width / 2:.1f}" y="{height - 64}" text-anchor="middle">Mean adjacent-record BGE cosine</text>'
        )
        elements.append(
            f'<text class="label" transform="translate({left - 53},{top + panel_height / 2}) rotate(-90)" text-anchor="middle">RR minus best conventional</text>'
        )
    legend_x = 390
    for index, domain in enumerate(("scifact", "nfcorpus", "fiqa")):
        x = legend_x + index * 88
        elements.append(f'<circle cx="{x}" cy="455" r="4" fill="{colors[domain]}" fill-opacity="0.7"/>')
        elements.append(f'<text class="tick" x="{x + 8}" y="459">{domain}</text>')
    elements.append('<circle cx="680" cy="455" r="5" fill="black"/>')
    elements.append('<text class="tick" x="689" y="459">bin mean and 95% CI</text>')
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def write_report(
    path: Path,
    summary: Sequence[dict[str, Any]],
    pairwise: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    keyed = {(row["method"], row["metric"]): row for row in summary}
    lines = [
        "# OCR curation extension",
        "",
        f"- Condition: `{payload['condition']}`",
        f"- Streams: `{payload['streams']}`; records: `{payload['records']}`",
        f"- Exact gold joins in candidate set: `{payload['candidate_exact_join_recall']:.4f}`",
        "",
        "| Method | Clean yield 90 | Partition F1 | Predicted chunks | Count MAE | Count bias |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        clean = keyed[(method, "clean_unit_yield_90")]
        partition = keyed[(method, "partition_f1")]
        count = keyed[(method, "predicted_chunks")]
        mae = keyed[(method, "count_mae")]
        bias = keyed[(method, "count_signed_bias")]
        lines.append(
            f"| `{method}` | {clean['mean']:.3f} [{clean['ci_low']:.3f}, {clean['ci_high']:.3f}] "
            f"| {partition['mean']:.3f} [{partition['ci_low']:.3f}, {partition['ci_high']:.3f}] "
            f"| {count['mean']:.2f} | {mae['mean']:.2f} | {bias['mean']:+.2f} |"
        )
    lines.extend(["", "## Paired RR comparisons", ""])
    for metric, comparisons in pairwise.items():
        lines.append(f"- `{metric}`")
        for name, value in comparisons.items():
            lines.append(
                f"  - `{name}`: {value['delta']:.4f} "
                f"[{value['ci_low']:.4f}, {value['ci_high']:.4f}]"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("calibration", "evaluation"), required=True)
    parser.add_argument(
        "--condition",
        choices=("primary_180dpi", "degraded_110dpi", "flattened_original"),
        required=True,
    )
    parser.add_argument("--protocol-path", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-results-path", type=Path)
    parser.add_argument("--calibration-path", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    corpus, streams = load_ocr_streams(args.corpus_path)
    if str(corpus["condition"]) != args.condition:
        raise ValueError("corpus condition mismatch")
    expected = 15 if args.phase == "calibration" else 60
    if len(streams) != expected:
        raise ValueError(f"expected {expected} streams, found {len(streams)}")
    protocol_hash = sha256_json(protocol)
    calibration = None
    if args.phase == "evaluation":
        if args.calibration_path is None:
            raise ValueError("evaluation requires --calibration-path")
        calibration = json.loads(args.calibration_path.read_text(encoding="utf-8"))
        if calibration["protocol_sha256"] != protocol_hash:
            raise ValueError("calibration protocol mismatch")
        if calibration["condition"] != args.condition:
            raise ValueError("calibration condition mismatch")
    if args.condition != "flattened_original" and args.base_results_path is None:
        raise ValueError("OCR conditions require frozen v2 base results")
    preregistration = {
        **protocol,
        "runtime": {
            "phase": args.phase,
            "condition": args.condition,
            "corpus_sha256": sha256_file(args.corpus_path),
            "stream_ids": [stream.stream_id for stream in streams],
            "base_results_sha256": None
            if args.base_results_path is None
            else sha256_file(args.base_results_path),
            "calibration_sha256": None
            if args.calibration_path is None
            else sha256_file(args.calibration_path),
            "device": resolved_device(args.device),
            "dtype": args.dtype,
            "bootstrap_samples": int(args.bootstrap_samples),
        },
    }
    preregistration_path = args.output_dir / "preregistration.json"
    if preregistration_path.exists():
        if json.loads(preregistration_path.read_text(encoding="utf-8")) != preregistration:
            raise ValueError("existing preregistration differs")
    else:
        atomic_json(preregistration_path, preregistration)

    result_path = args.output_dir / "stream_results.json"
    results: dict[str, dict[str, Any]] = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.exists() and args.resume
        else {}
    )
    base_results = (
        {}
        if args.base_results_path is None
        else json.loads(args.base_results_path.read_text(encoding="utf-8"))
    )
    embedding_scores: dict[str, dict[str, float]] = {}
    if args.condition == "flattened_original" and args.base_results_path is None:
        embedding_path = args.output_dir / "embedding_scores.json"
        if embedding_path.exists() and args.resume:
            embedding_scores = json.loads(embedding_path.read_text(encoding="utf-8"))
        if len(embedding_scores) < len(streams):
            device = resolved_device(args.device)
            tokenizer = AutoTokenizer.from_pretrained(
                CHUNKER_MODEL,
                revision=CHUNKER_REVISION,
                local_files_only=args.local_files_only,
            )
            embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
            for index, stream in enumerate(streams, start=1):
                if stream.stream_id in embedding_scores:
                    continue
                ids, offsets = encode_offsets(tokenizer, stream.text)
                edges, _, _ = stream_candidate_edges(stream.text, offsets, window=WINDOW)
                values = embedding_boundary_scores(
                    embedder, ids, offsets, stream.text, edges, window=64, batch_size=32
                )
                embedding_scores[stream.stream_id] = {
                    str(edge): float(value) for edge, value in values.items()
                }
                atomic_json(embedding_path, embedding_scores)
                print(f"[embedding {index}/{len(streams)}] {stream.stream_id}", flush=True)
            del embedder, tokenizer
            clear_memory(device)

    pending = []
    for stream in streams:
        local = results.get(stream.stream_id)
        if local is None or any(method not in local.get("scores", {}) for method in SCORED_METHODS):
            pending.append(stream)
    if pending:
        device = resolved_device(args.device)
        print(f"[model] loading {CHUNKER_MODEL} on {device}", flush=True)
        backend = HFHiddenBackend.load(
            CHUNKER_MODEL,
            revision=CHUNKER_REVISION,
            device=device,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
        )
        for index, stream in enumerate(streams, start=1):
            local = results.get(stream.stream_id)
            if local is not None and all(
                method in local.get("scores", {}) for method in SCORED_METHODS
            ):
                continue
            if args.condition == "flattened_original" and args.base_results_path is None:
                precomputed = {
                    int(edge): float(value)
                    for edge, value in embedding_scores[stream.stream_id].items()
                }
                local = score_flattened_original(
                    stream, backend, precomputed, seed=int(protocol.get("seed", 20260714))
                )
            else:
                local = extend_existing_result(stream, base_results[stream.stream_id], backend)
            results[stream.stream_id] = local
            atomic_json(result_path, results)
            clear_memory(device)
            print(f"[score {index}/{len(streams)}] {stream.stream_id}", flush=True)
        del backend
        clear_memory(device)

    if set(results) != {stream.stream_id for stream in streams}:
        raise ValueError("result stream IDs do not match corpus")
    if args.phase == "calibration":
        penalties, curves = calibrate_penalties(results)
        calibration = {
            "protocol_sha256": protocol_hash,
            "condition": args.condition,
            "streams": len(streams),
            "penalties": penalties,
        }
        atomic_json(args.output_dir / "calibration.json", calibration)
        write_csv(args.output_dir / "calibration_curves.csv", curves)
    else:
        penalties = {str(key): float(value) for key, value in calibration["penalties"].items()}
    rows = materialize_rows(results, penalties)
    atomic_json(result_path, results)
    write_csv(args.output_dir / "curation_rows.csv", rows)

    payload = {
        "phase": args.phase,
        "condition": args.condition,
        "streams": len(streams),
        "records": sum(len(stream.records) for stream in streams),
        "candidate_exact_join_recall": statistics.fmean(
            float(result["candidate_gold_recall"]) for result in results.values()
        ),
        "protocol_sha256": protocol_hash,
        "seconds": time.perf_counter() - start,
    }
    if args.phase == "evaluation":
        summary, domain_summary, pairwise = summarize_results(
            rows, samples=args.bootstrap_samples, seed=int(protocol.get("seed", 20260714))
        )
        write_csv(args.output_dir / "method_summary.csv", summary)
        write_csv(args.output_dir / "domain_summary.csv", domain_summary)
        atomic_json(args.output_dir / "pairwise.json", pairwise)
        if args.condition == "primary_180dpi":
            similarity_analysis(
                rows,
                args.output_dir,
                samples=args.bootstrap_samples,
                seed=int(protocol.get("seed", 20260714)) + 10_000,
            )
        write_report(args.output_dir / "report.md", summary, pairwise, payload)
    atomic_json(args.output_dir / "summary.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
