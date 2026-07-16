"""Matched-budget benchmark of model-native atom segmentations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from experiments.run_cut_damage import (
    SourceSpec,
    TextChunk,
    cosine_distance,
    fetch_sources,
    local_features,
    next_token_nll,
    packed_chunks,
    stable_hash,
    write_csv,
)
from right_reset_atomizer.hidden import HFHiddenBackend
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


ORACLE_MODEL = "Qwen/Qwen3-4B-Base"
ORACLE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
EVALUATOR_MODEL = "gpt2"
EVALUATOR_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


SOURCES = (
    SourceSpec("pride", "fiction", "https://www.gutenberg.org/files/1342/1342-0.txt"),
    SourceSpec("moby_dick", "fiction", "https://www.gutenberg.org/files/2701/2701-0.txt"),
    SourceSpec("dracula", "fiction", "https://www.gutenberg.org/files/345/345-0.txt"),
    SourceSpec("jekyll", "fiction", "https://www.gutenberg.org/files/43/43-0.txt"),
    SourceSpec("origin", "scientific", "https://www.gutenberg.org/files/1228/1228-0.txt"),
    SourceSpec("prince", "argumentative", "https://www.gutenberg.org/files/1232/1232-0.txt"),
    SourceSpec("republic", "dialogue", "https://www.gutenberg.org/files/1497/1497-0.txt"),
    SourceSpec("common_sense", "argumentative", "https://www.gutenberg.org/files/147/147-0.txt"),
    SourceSpec(
        "rust_ownership",
        "technical",
        "https://raw.githubusercontent.com/rust-lang/book/"
        "8cc0cb138998ee0502504ca1247b51de9161197c/src/ch04-01-what-is-ownership.md",
    ),
    SourceSpec(
        "pytorch_autograd",
        "technical",
        "https://raw.githubusercontent.com/pytorch/tutorials/"
        "8e14c2a355fe79268016e2be53a11797285ef428/"
        "beginner_source/basics/autogradqs_tutorial.py",
    ),
)


METHODS = (
    "right_reset",
    "oracle_output_invariance",
    "attention_isolation",
    "boundary_surprisal",
    "residual_jump",
    "embedding_jump",
    "punctuation",
    "sentence",
    "fixed_grid",
    "random_seeded",
)


def encode_with_offsets(backend: HFHiddenBackend, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    encoded = backend.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    return ids, offsets


def choose_chunks(
    tokenizer: Any,
    source_records: Sequence[dict[str, str]],
    *,
    max_tokens: int,
    chunks_per_source: int,
    seed: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    minimum = max(64, max_tokens - 20)
    for source in source_records:
        candidates = [
            text
            for text in packed_chunks(tokenizer, source["text"], max_tokens)
            if len(tokenizer(text, add_special_tokens=False)["input_ids"]) >= minimum
        ]
        if len(candidates) < chunks_per_source:
            raise RuntimeError(
                f"{source['name']} produced only {len(candidates)} near-full chunks"
            )
        rng = random.Random(stable_hash(f"{source['name']}:{seed}"))
        indices = sorted(rng.sample(range(len(candidates)), chunks_per_source))
        for local_index, candidate_index in enumerate(indices):
            chunks.append(
                TextChunk(
                    source=source["name"],
                    kind=source["kind"],
                    index=local_index,
                    text=candidates[candidate_index],
                )
            )
    return chunks


def percentile_utilities(scores: dict[int, float], valid_edges: Sequence[int]) -> dict[int, float]:
    ordered = sorted(valid_edges, key=lambda edge: (float(scores[edge]), edge))
    output: dict[int, float] = {}
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and scores[ordered[end]] == scores[ordered[cursor]]:
            end += 1
        rank = (cursor + end - 1) / 2.0
        value = 0.5 if len(ordered) == 1 else rank / (len(ordered) - 1)
        for edge in ordered[cursor:end]:
            output[edge] = float(value)
        cursor = end
    return output


def fixed_k_segments(
    *,
    token_count: int,
    utilities: dict[int, float],
    atom_count: int,
    min_tokens: int,
    max_tokens: int,
    target_tokens: int,
    length_penalty: float,
) -> list[tuple[int, int]]:
    if atom_count < 1:
        raise ValueError("atom_count must be positive")
    if token_count < atom_count * min_tokens or token_count > atom_count * max_tokens:
        raise ValueError("atom_count is infeasible under the length constraints")
    negative = float("-inf")
    dp = [[negative] * (token_count + 1) for _ in range(atom_count + 1)]
    previous: list[list[int | None]] = [
        [None] * (token_count + 1) for _ in range(atom_count + 1)
    ]
    dp[0][0] = 0.0
    for segments in range(1, atom_count + 1):
        earliest = segments * min_tokens
        latest = min(token_count, segments * max_tokens)
        for end in range(earliest, latest + 1):
            start_low = max((segments - 1) * min_tokens, end - max_tokens)
            start_high = min((segments - 1) * max_tokens, end - min_tokens)
            for start in range(start_low, start_high + 1):
                if not math.isfinite(dp[segments - 1][start]):
                    continue
                if segments < atom_count and end == token_count:
                    continue
                if segments > 1 and (start - 1) not in utilities:
                    continue
                if segments < atom_count and (end - 1) not in utilities:
                    continue
                length_cost = float(length_penalty) * (
                    (end - start - target_tokens) / max(1, target_tokens)
                ) ** 2
                boundary_gain = 0.0 if segments == atom_count else utilities[end - 1]
                value = dp[segments - 1][start] + boundary_gain - length_cost
                if value > dp[segments][end]:
                    dp[segments][end] = value
                    previous[segments][end] = start
    if not math.isfinite(dp[atom_count][token_count]):
        raise ValueError("no feasible fixed-count segmentation exists")
    spans = []
    end = token_count
    for segments in range(atom_count, 0, -1):
        start = previous[segments][end]
        if start is None:
            raise RuntimeError("segmentation backtrace is incomplete")
        spans.append((start, end))
        end = start
    spans.reverse()
    return spans


@torch.no_grad()
def attention_isolation_scores(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    *,
    layer: int,
    window: int,
    skip: int,
) -> dict[int, float]:
    setter = getattr(backend.model, "set_attn_implementation", None)
    if not callable(setter):
        raise RuntimeError("model cannot switch to eager attention")
    setter("eager")
    try:
        output = backend.model(
            input_ids=ids.to(backend.device).unsqueeze(0),
            output_attentions=True,
            use_cache=False,
        )
    finally:
        setter("sdpa")
    attentions = getattr(output, "attentions", None)
    if not attentions:
        raise RuntimeError("model did not return attention weights")
    layer_index = max(0, min(len(attentions) - 1, int(layer) - 1))
    attention = attentions[layer_index][0].detach().cpu().float()
    scores = {}
    for edge in edges:
        boundary = edge + 1
        queries = attention[:, boundary + skip : boundary + window, :boundary]
        crossing_mass = float(queries.sum(dim=-1).mean().item())
        scores[edge] = -crossing_mass
    return scores


@torch.no_grad()
def exact_reset_nll_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    *,
    window: int,
    skip: int,
    batch_size: int,
) -> dict[int, float]:
    full_nll = next_token_nll(backend, ids)
    output: dict[int, float] = {}
    for batch_start in range(0, len(edges), batch_size):
        batch_edges = list(edges[batch_start : batch_start + batch_size])
        reset_ids = torch.stack(
            [ids[edge + 1 : edge + 1 + window] for edge in batch_edges]
        ).to(backend.device)
        position_ids = torch.stack(
            [torch.arange(edge + 1, edge + 1 + window) for edge in batch_edges]
        ).to(backend.device)
        logits = backend.model(
            input_ids=reset_ids,
            position_ids=position_ids,
            use_cache=False,
        ).logits.detach().cpu().float()
        for row, edge in enumerate(batch_edges):
            reset_nll = F.cross_entropy(
                logits[row, skip : window - 1],
                reset_ids[row, skip + 1 :].detach().cpu(),
                reduction="none",
            )
            start = edge + 1
            reference = full_nll[start + skip : start + window - 1]
            output[edge] = float((reset_nll - reference).mean().item())
    return output


@torch.no_grad()
def external_boundary_damage(
    backend: HFHiddenBackend,
    text: str,
    edge_char_positions: dict[int, int],
    *,
    window: int,
    skip: int,
    batch_size: int,
) -> dict[int, float]:
    examples = []
    for edge, position in edge_char_positions.items():
        prefix = backend.tokenizer(text[:position], add_special_tokens=False)["input_ids"]
        suffix = backend.tokenizer(text[position:], add_special_tokens=False)["input_ids"]
        if not prefix or len(suffix) < window:
            continue
        examples.append((edge, prefix, suffix[:window]))
    output: dict[int, float] = {}
    for batch_start in range(0, len(examples), batch_size):
        batch = examples[batch_start : batch_start + batch_size]
        max_full = max(len(prefix) + window for _, prefix, _ in batch)
        full_ids = torch.full(
            (len(batch), max_full),
            int(backend.pad_token_id),
            device=backend.device,
            dtype=torch.long,
        )
        full_mask = torch.zeros_like(full_ids)
        full_positions = torch.zeros_like(full_ids)
        reset_ids = torch.empty(
            (len(batch), window),
            device=backend.device,
            dtype=torch.long,
        )
        reset_positions = torch.empty_like(reset_ids)
        prefix_lengths = []
        for row, (_, prefix, suffix) in enumerate(batch):
            prefix_length = len(prefix)
            combined = torch.tensor([*prefix, *suffix], device=backend.device)
            full_ids[row, : len(combined)] = combined
            full_mask[row, : len(combined)] = 1
            full_positions[row, : len(combined)] = torch.arange(
                len(combined), device=backend.device
            )
            reset_ids[row] = torch.tensor(suffix, device=backend.device)
            reset_positions[row] = torch.arange(
                prefix_length,
                prefix_length + window,
                device=backend.device,
            )
            prefix_lengths.append(prefix_length)
        full_logits = backend.model(
            input_ids=full_ids,
            attention_mask=full_mask,
            position_ids=full_positions,
            use_cache=False,
        ).logits.detach().cpu().float()
        reset_logits = backend.model(
            input_ids=reset_ids,
            position_ids=reset_positions,
            use_cache=False,
        ).logits.detach().cpu().float()
        targets = reset_ids.detach().cpu()
        for row, (edge, _, _) in enumerate(batch):
            prefix_length = prefix_lengths[row]
            reset_nll = F.cross_entropy(
                reset_logits[row, skip : window - 1],
                targets[row, skip + 1 :],
                reduction="none",
            )
            full_nll = F.cross_entropy(
                full_logits[
                    row,
                    prefix_length + skip : prefix_length + window - 1,
                ],
                targets[row, skip + 1 :],
                reduction="none",
            )
            output[edge] = float((reset_nll - full_nll).mean().item())
    return output


def atom_count_for(token_count: int, target: int, minimum: int, maximum: int) -> int:
    ideal = max(1, int(round(token_count / target)))
    lower = math.ceil(token_count / maximum)
    upper = token_count // minimum
    if lower > upper:
        raise ValueError("document cannot satisfy atom length constraints")
    return max(lower, min(upper, ideal))


@torch.no_grad()
def score_document(
    oracle: HFHiddenBackend,
    evaluator: HFHiddenBackend,
    chunk: TextChunk,
    args: argparse.Namespace,
    layer: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids, offsets = encode_with_offsets(oracle, chunk.text)
    if len(ids) > int(args.max_tokens):
        ids = ids[: int(args.max_tokens)]
        offsets = offsets[: int(args.max_tokens)]
    token_count = int(ids.numel())
    full_hidden = oracle.hidden_for_ids(ids, layer=layer)
    rr = right_reset_boundary_strengths(
        backend=oracle,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=layer,
            reset_window_tokens=int(args.oracle_window),
            reset_skip_first=int(args.skip),
            reset_batch_size=int(args.oracle_batch_size),
            require_full_window=True,
            position_mode="preserve",
        ),
    )
    candidate_edges = [
        edge
        for edge, valid in enumerate(rr.valid)
        if valid and edge + 1 >= int(args.min_tokens)
    ]
    char_positions = {edge: offsets[edge + 1][0] for edge in candidate_edges}
    external_damage = external_boundary_damage(
        evaluator,
        chunk.text,
        char_positions,
        window=int(args.evaluator_window),
        skip=int(args.skip),
        batch_size=int(args.evaluator_batch_size),
    )
    valid_edges = sorted(set(candidate_edges) & set(external_damage))
    if not valid_edges:
        raise RuntimeError(f"no jointly valid edges for {chunk.doc_id}")

    hidden = full_hidden[0] if full_hidden.dim() == 3 else full_hidden
    embeddings = oracle.model.get_input_embeddings()(ids.to(oracle.device)).detach().cpu().float()
    oracle_nll = next_token_nll(oracle, ids)
    oracle_damage = exact_reset_nll_damage(
        oracle,
        ids,
        valid_edges,
        window=int(args.oracle_window),
        skip=int(args.skip),
        batch_size=int(args.oracle_batch_size),
    )
    attention_scores = attention_isolation_scores(
        oracle,
        ids,
        valid_edges,
        layer=layer,
        window=int(args.oracle_window),
        skip=int(args.skip),
    )
    baseline_window = int(args.baseline_window)
    method_scores: dict[str, dict[int, float]] = {method: {} for method in METHODS}
    atom_count = atom_count_for(
        token_count,
        int(args.target_tokens),
        int(args.min_tokens),
        int(args.max_atom_tokens),
    )
    ideal_cuts = [round(index * token_count / atom_count) for index in range(1, atom_count)]
    for edge in valid_edges:
        boundary = edge + 1
        left_embedding = embeddings[max(0, boundary - baseline_window) : boundary].mean(dim=0)
        right_embedding = embeddings[
            boundary : min(token_count, boundary + baseline_window)
        ].mean(dim=0)
        _, _, labels = local_features(chunk.text, offsets, edge)
        method_scores["right_reset"][edge] = float(rr.strength[edge])
        method_scores["oracle_output_invariance"][edge] = -oracle_damage[edge]
        method_scores["attention_isolation"][edge] = attention_scores[edge]
        method_scores["boundary_surprisal"][edge] = float(oracle_nll[edge])
        method_scores["residual_jump"][edge] = cosine_distance(hidden[edge], hidden[edge + 1])
        method_scores["embedding_jump"][edge] = cosine_distance(left_embedding, right_embedding)
        method_scores["punctuation"][edge] = float(labels["punctuation"])
        method_scores["sentence"][edge] = float(labels["sentence"])
        method_scores["fixed_grid"][edge] = -float(
            min(abs(boundary - cut) for cut in ideal_cuts)
        )
        method_scores["random_seeded"][edge] = random.Random(
            stable_hash(f"{chunk.doc_id}:{edge}:{args.seed}")
        ).random()

    rows = []
    for method in METHODS:
        utilities = percentile_utilities(method_scores[method], valid_edges)
        spans = fixed_k_segments(
            token_count=token_count,
            utilities=utilities,
            atom_count=atom_count,
            min_tokens=int(args.min_tokens),
            max_tokens=int(args.max_atom_tokens),
            target_tokens=int(args.target_tokens),
            length_penalty=float(args.length_penalty),
        )
        selected = {end - 1 for _, end in spans[:-1]}
        if not selected <= set(valid_edges):
            raise RuntimeError(f"{method} selected an invalid edge")
        selected_damage = [external_damage[edge] for edge in selected]
        internal_damage = [
            external_damage[edge] for edge in valid_edges if edge not in selected
        ]
        rows.append(
            {
                "source": chunk.source,
                "kind": chunk.kind,
                "doc_id": chunk.doc_id,
                "method": method,
                "tokens": token_count,
                "atom_count": atom_count,
                "cut_count": len(selected),
                "mean_selected_damage": statistics.fmean(selected_damage),
                "mean_internal_damage": statistics.fmean(internal_damage),
                "separation_margin": (
                    statistics.fmean(internal_damage) - statistics.fmean(selected_damage)
                ),
                "selected_edges": json.dumps(sorted(selected)),
                "spans": json.dumps(spans),
            }
        )
    return rows, {
        "source": chunk.source,
        "kind": chunk.kind,
        "doc_id": chunk.doc_id,
        "tokens": token_count,
        "candidate_edges": len(valid_edges),
        "atom_count": atom_count,
        "external_damage_mean": statistics.fmean(external_damage[edge] for edge in valid_edges),
    }


def cluster_bootstrap(
    values: dict[str, float],
    source_by_doc: dict[str, str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    sources = sorted(set(source_by_doc.values()))
    docs = {
        source: [doc for doc, value in source_by_doc.items() if value == source]
        for source in sources
    }
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(samples):
        sampled = rng.choice(sources, size=len(sources), replace=True)
        local = [values[doc] for source in sampled for doc in docs[str(source)]]
        means.append(statistics.fmean(local))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def best_baseline_delta_ci(
    margins: dict[str, dict[str, float]],
    source_by_doc: dict[str, str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    sources = sorted(set(source_by_doc.values()))
    docs = {
        source: [doc for doc, value in source_by_doc.items() if value == source]
        for source in sources
    }
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        sampled = rng.choice(sources, size=len(sources), replace=True)
        local_docs = [doc for source in sampled for doc in docs[str(source)]]
        rr = statistics.fmean(margins["right_reset"][doc] for doc in local_docs)
        best = max(
            statistics.fmean(margins[method][doc] for doc in local_docs)
            for method in METHODS
            if method != "right_reset"
        )
        deltas.append(rr - best)
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_by_doc = {
        str(row["doc_id"]): str(row["source"])
        for row in rows
    }
    margins: dict[str, dict[str, float]] = {}
    summary = []
    for index, method in enumerate(METHODS):
        local = [row for row in rows if row["method"] == method]
        by_doc = {str(row["doc_id"]): float(row["separation_margin"]) for row in local}
        margins[method] = by_doc
        low, high = cluster_bootstrap(
            by_doc,
            source_by_doc,
            samples=bootstrap_samples,
            seed=seed + index,
        )
        summary.append(
            {
                "method": method,
                "documents": len(local),
                "mean_separation_margin": statistics.fmean(by_doc.values()),
                "margin_ci_low": low,
                "margin_ci_high": high,
                "mean_selected_damage": statistics.fmean(
                    float(row["mean_selected_damage"]) for row in local
                ),
            }
        )
    rr = next(row for row in summary if row["method"] == "right_reset")
    baselines = [row for row in summary if row["method"] != "right_reset"]
    best = max(baselines, key=lambda row: float(row["mean_separation_margin"]))
    best_name = str(best["method"])
    observed_delta = float(rr["mean_separation_margin"]) - float(best["mean_separation_margin"])
    delta_low, delta_high = best_baseline_delta_ci(
        margins,
        source_by_doc,
        samples=bootstrap_samples,
        seed=seed + 1000,
    )
    source_margins = {}
    source_wins = {}
    for source in sorted(set(source_by_doc.values())):
        docs = [doc for doc, value in source_by_doc.items() if value == source]
        source_margins[source] = statistics.fmean(margins["right_reset"][doc] for doc in docs)
        source_wins[source] = statistics.fmean(
            margins["right_reset"][doc] - margins[best_name][doc] for doc in docs
        )
    required_sources = math.ceil(0.8 * len(source_margins))
    assessment = {
        "primary_metric": "mean per-document external causal atom separation margin",
        "right_reset": float(rr["mean_separation_margin"]),
        "right_reset_ci": [float(rr["margin_ci_low"]), float(rr["margin_ci_high"])],
        "best_baseline": best_name,
        "best_baseline_value": float(best["mean_separation_margin"]),
        "paired_delta": observed_delta,
        "selection_adjusted_delta_ci": [delta_low, delta_high],
        "source_margins": source_margins,
        "source_deltas": source_wins,
        "positive_margin_sources": sum(value > 0 for value in source_margins.values()),
        "required_positive_sources": required_sources,
    }
    assessment["passes_frozen_criteria"] = bool(
        assessment["right_reset"] > 0.0
        and assessment["right_reset_ci"][0] > 0.0
        and assessment["paired_delta"] > 0.0
        and assessment["selection_adjusted_delta_ci"][0] > 0.0
        and assessment["positive_margin_sources"] >= required_sources
    )
    return summary, assessment


def preregistration(
    args: argparse.Namespace,
    source_records: Sequence[dict[str, str]],
) -> dict[str, Any]:
    return {
        "protocol": "right_reset_causal_atoms.v1",
        "status": "frozen_before_atom_scoring",
        "claim": (
            "At a matched atom count, RR cuts have lower external causal damage than "
            "internal edges and competing segmentation methods."
        ),
        "oracle": {
            "model": args.oracle_model,
            "revision": args.oracle_revision,
            "layer_depth": args.layer_depth,
            "window": args.oracle_window,
            "skip": args.skip,
        },
        "external_evaluator": {
            "model": args.evaluator_model,
            "revision": args.evaluator_revision,
            "family_relation": "different architecture and tokenizer",
            "target": "suffix NLL increase after prefix removal with identical suffix IDs",
            "window": args.evaluator_window,
        },
        "sampling": {
            "sources": [
                {key: value for key, value in source.items() if key != "text"}
                for source in source_records
            ],
            "chunks_per_source": args.chunks_per_source,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
        "segmentation": {
            "fixed_atom_count": "round(tokens / target), clipped to feasible range",
            "min_tokens": args.min_tokens,
            "max_atom_tokens": args.max_atom_tokens,
            "target_tokens": args.target_tokens,
            "length_penalty": args.length_penalty,
            "common_valid_edge_mask": True,
            "within_document_percentile_scores": True,
        },
        "methods": list(METHODS),
        "primary_metric": (
            "mean per-document [mean external damage at non-selected eligible edges "
            "minus mean damage at selected atom boundaries]"
        ),
        "inference": (
            "source-cluster bootstrap; RR comparison selects the best baseline inside "
            "each bootstrap replicate"
        ),
        "success_criteria": {
            "right_reset_margin_above_zero": True,
            "right_reset_margin_ci_low_above_zero": True,
            "right_reset_above_best_baseline": True,
            "selection_adjusted_delta_ci_low_above_zero": True,
            "positive_source_fraction_at_least": 0.8,
        },
        "prior_work_disclosure": (
            "The earlier six-source Qwen-to-Qwen boundary experiment was positive. "
            "These sources and the GPT-2 evaluator were not used in that run."
        ),
    }


def write_report(
    path: Path,
    payload: dict[str, Any],
    summary: Sequence[dict[str, Any]],
) -> None:
    assessment = payload["assessment"]
    lines = [
        "# Matched-budget causal atom benchmark",
        "",
        f"- Documents: `{payload['documents']}` from `{payload['sources']}` fresh sources",
        f"- Oracle: `{payload['oracle']['model']}` layer `{payload['oracle']['layer']}`",
        f"- External evaluator: `{payload['evaluator']['model']}`",
        f"- Frozen criteria passed: `{assessment['passes_frozen_criteria']}`",
        "",
        "| Method | Separation margin | 95% CI | Selected-boundary damage |",
        "|---|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda value: float(value["mean_separation_margin"]), reverse=True):
        lines.append(
            f"| `{row['method']}` | {row['mean_separation_margin']:.4f} | "
            f"[{row['margin_ci_low']:.4f}, {row['margin_ci_high']:.4f}] | "
            f"{row['mean_selected_damage']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen assessment",
            "",
            f"- RR margin: `{assessment['right_reset']:.4f}`; CI `{assessment['right_reset_ci']}`",
            f"- Best baseline: `{assessment['best_baseline']}` at "
            f"`{assessment['best_baseline_value']:.4f}`",
            f"- RR gain: `{assessment['paired_delta']:.4f}`; selection-adjusted CI "
            f"`{assessment['selection_adjusted_delta_ci']}`",
            f"- Positive-margin sources: `{assessment['positive_margin_sources']}/"
            f"{len(assessment['source_margins'])}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_args(args: argparse.Namespace) -> None:
    if not 2 <= int(args.max_sources) <= len(SOURCES):
        raise ValueError(f"max_sources must be in [2, {len(SOURCES)}]")
    if int(args.chunks_per_source) < 1:
        raise ValueError("chunks_per_source must be positive")
    if not 0.0 < float(args.layer_depth) <= 1.0:
        raise ValueError("layer_depth must be in (0, 1]")
    if int(args.skip) < 0:
        raise ValueError("skip must be non-negative")
    if int(args.oracle_window) <= int(args.skip) + 1:
        raise ValueError("oracle_window must exceed skip + 1")
    if int(args.evaluator_window) <= int(args.skip) + 1:
        raise ValueError("evaluator_window must exceed skip + 1")
    if not 1 <= int(args.min_tokens) <= int(args.target_tokens) <= int(args.max_atom_tokens):
        raise ValueError("atom lengths must satisfy min <= target <= max")
    if int(args.max_tokens) < 3 * int(args.target_tokens):
        raise ValueError("max_tokens must accommodate at least three target atoms")
    if int(args.oracle_batch_size) < 1 or int(args.evaluator_batch_size) < 1:
        raise ValueError("batch sizes must be positive")
    if int(args.bootstrap_samples) < 1:
        raise ValueError("bootstrap_samples must be positive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-model", default=ORACLE_MODEL)
    parser.add_argument("--oracle-revision", default=ORACLE_REVISION)
    parser.add_argument("--evaluator-model", default=EVALUATOR_MODEL)
    parser.add_argument("--evaluator-revision", default=EVALUATOR_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/causal_atoms"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/causal_atom_benchmark"))
    parser.add_argument("--max-sources", type=int, default=len(SOURCES))
    parser.add_argument("--chunks-per-source", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--oracle-window", type=int, default=24)
    parser.add_argument("--evaluator-window", type=int, default=24)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--min-tokens", type=int, default=16)
    parser.add_argument("--max-atom-tokens", type=int, default=48)
    parser.add_argument("--target-tokens", type=int, default=32)
    parser.add_argument("--length-penalty", type=float, default=0.10)
    parser.add_argument("--baseline-window", type=int, default=8)
    parser.add_argument("--oracle-batch-size", type=int, default=8)
    parser.add_argument("--evaluator-batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260710)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_records = fetch_sources(args.cache_dir, SOURCES[: int(args.max_sources)])
    frozen = preregistration(args, source_records)
    prereg_path = args.output_dir / "preregistration.json"
    if prereg_path.exists():
        if json.loads(prereg_path.read_text(encoding="utf-8")) != frozen:
            raise RuntimeError("existing preregistration does not match this configuration")
    else:
        prereg_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    started = time.perf_counter()
    oracle = HFHiddenBackend.load(
        args.oracle_model,
        revision=args.oracle_revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    evaluator = HFHiddenBackend.load(
        args.evaluator_model,
        revision=args.evaluator_revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    layers = int(getattr(oracle.model.config, "num_hidden_layers"))
    layer = max(1, min(layers, int(round(layers * float(args.layer_depth)))))
    chunks = choose_chunks(
        oracle.tokenizer,
        source_records,
        max_tokens=int(args.max_tokens),
        chunks_per_source=int(args.chunks_per_source),
        seed=int(args.seed),
    )
    rows = []
    docs = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"[{index}/{len(chunks)}] {chunk.doc_id}", flush=True)
        local_rows, metadata = score_document(oracle, evaluator, chunk, args, layer)
        rows.extend(local_rows)
        docs.append(metadata)
    summary, assessment = summarize(
        rows,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    payload = {
        "format": "right_reset_causal_atoms.v1",
        "documents": len(chunks),
        "sources": len(source_records),
        "oracle": {
            "model": args.oracle_model,
            "revision": args.oracle_revision,
            "layer": layer,
            "dtype": oracle.model_dtype,
        },
        "evaluator": {
            "model": args.evaluator_model,
            "revision": args.evaluator_revision,
            "dtype": evaluator.model_dtype,
        },
        "document_metadata": docs,
        "method_summary": summary,
        "assessment": assessment,
        "seconds": float(time.perf_counter() - started),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "source_manifest": [
            {key: value for key, value in source.items() if key != "text"}
            for source in source_records
        ],
    }
    write_csv(args.output_dir / "document_methods.csv", rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "report.md", payload, summary)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "documents": len(chunks),
                "passes": assessment["passes_frozen_criteria"],
                "seconds": payload["seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
