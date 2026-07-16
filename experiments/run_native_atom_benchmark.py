"""Same-model matched-budget benchmark for model-native RR atoms."""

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

from experiments.run_causal_atom_benchmark import (
    SOURCES,
    atom_count_for,
    attention_isolation_scores,
    cluster_bootstrap,
    encode_with_offsets,
    fixed_k_segments,
    percentile_utilities,
)
from experiments.run_cut_damage import (
    TextChunk,
    cosine_distance,
    fetch_sources,
    local_features,
    next_token_nll,
    packed_chunks,
    stable_hash,
    write_csv,
)
from right_reset_atomizer.hidden import HFHiddenBackend, model_num_hidden_layers
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


MODEL = "Qwen/Qwen3-4B-Base"
MODEL_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"


METHODS = (
    "right_reset",
    "output_kl_oracle",
    "output_nll_invariance",
    "attention_isolation",
    "boundary_surprisal",
    "window_surprisal",
    "ppl_minimum",
    "residual_jump",
    "embedding_jump",
    "punctuation",
    "sentence",
    "fixed_grid",
    "random_seeded",
)


COMPARISON_METHODS = tuple(method for method in METHODS if method != "output_kl_oracle")


def method_segments(
    *,
    method: str,
    token_count: int,
    scores: dict[int, float],
    atom_count: int,
    min_tokens: int,
    max_tokens: int,
    target_tokens: int,
    length_penalty: float,
) -> list[tuple[int, int]]:
    """Select fixed-count spans, with a literal primary-target upper bound.

    Ordinary methods receive within-document percentile calibration and the
    common soft length prior.  The output-KL oracle is excluded from method
    comparisons and instead optimizes raw negative KL with only the frozen hard
    count and length constraints.  Its margin is therefore a true upper bound
    for every admissible segmentation in the benchmark.
    """

    if str(method) == "output_kl_oracle":
        utilities = {int(edge): float(value) for edge, value in scores.items()}
        local_length_penalty = 0.0
    else:
        utilities = percentile_utilities(scores, sorted(scores))
        local_length_penalty = float(length_penalty)
    return fixed_k_segments(
        token_count=int(token_count),
        utilities=utilities,
        atom_count=int(atom_count),
        min_tokens=int(min_tokens),
        max_tokens=int(max_tokens),
        target_tokens=int(target_tokens),
        length_penalty=local_length_penalty,
    )


def mean_window_surprisal_scores(
    full_nll: torch.Tensor,
    edges: Sequence[int],
    *,
    window: int,
    skip: int,
) -> dict[int, float]:
    """Average observed-token NLL over the same positions as output evaluation.

    This is the token-edge analogue of utterance-level loss chunking: high mean
    NLL means that the continuation is comparatively surprising under its full
    context.  The first reset positions are omitted so the score uses exactly
    the realized tokens available to the reset-vs-full NLL comparator.
    """

    if int(window) <= int(skip) + 1:
        raise ValueError("window must exceed skip + 1")
    output: dict[int, float] = {}
    for edge in edges:
        start = int(edge) + 1
        values = full_nll[start + int(skip) : start + int(window) - 1]
        if int(values.numel()) != int(window) - int(skip) - 1:
            raise ValueError("edge does not have a complete surprisal window")
        output[int(edge)] = float(values.mean().item())
    return output


def ppl_minimum_scores(
    text: str,
    offsets: Sequence[tuple[int, int]],
    full_nll: torch.Tensor,
    edges: Sequence[int],
) -> dict[int, float]:
    """Matched-budget adaptation of sentence-level PPL-minimum chunking.

    The reference algorithm computes mean token loss for each sentence and
    splits after local perplexity minima.  Here local-minimum prominence ranks
    sentence-ending token edges, while non-sentence edges remain available at
    lower utility so every method can use the common fixed-count DP.
    """

    token_count = len(offsets)
    if token_count < 2 or int(full_nll.numel()) != token_count - 1:
        raise ValueError("offsets and full_nll must describe one token sequence")
    edge_set = {int(edge) for edge in edges}
    if not edge_set:
        return {}

    sentence_ends = []
    for edge in range(token_count - 1):
        _, _, labels = local_features(text, offsets, edge)
        if bool(labels["sentence"]):
            sentence_ends.append(edge)
    if not sentence_ends or sentence_ends[-1] != token_count - 1:
        sentence_ends.append(token_count - 1)

    sentence_ppl: list[float] = []
    start = 0
    for end in sentence_ends:
        # Token t is scored by full_nll[t - 1].  The document's first token has
        # no causal prediction and is therefore omitted.
        first_prediction = max(0, start - 1)
        losses = full_nll[first_prediction:end]
        if int(losses.numel()) == 0:
            losses = full_nll[max(0, min(end, token_count - 2)) : max(0, min(end, token_count - 2)) + 1]
        mean_nll = float(losses.mean().item())
        sentence_ppl.append(math.exp(min(mean_nll, 20.0)))
        start = end + 1

    prominence: dict[int, float] = {}
    for index in range(1, len(sentence_ends) - 1):
        previous = sentence_ppl[index - 1]
        current = sentence_ppl[index]
        following = sentence_ppl[index + 1]
        is_minimum = current < previous and current <= following
        if is_minimum:
            value = max(previous - current, following - current)
        else:
            value = -min(abs(current - previous), abs(current - following))
        prominence[sentence_ends[index]] = float(value)

    floor = min(prominence.values(), default=0.0) - 1.0
    return {
        edge: float(prominence.get(edge, floor - (0.0 if edge in sentence_ends else 1.0)))
        for edge in sorted(edge_set)
    }


def is_word_boundary(
    text: str,
    offsets: Sequence[tuple[int, int]],
    edge: int,
) -> bool:
    """Return false only when a token edge is inside an alphanumeric/underscore word."""

    if edge < 0 or edge + 1 >= len(offsets):
        raise IndexError("edge is outside token offsets")
    position = int(offsets[edge + 1][0])
    if position <= 0 or position >= len(text):
        return True
    left = text[position - 1]
    right = text[position]
    return not ((left.isalnum() or left == "_") and (right.isalnum() or right == "_"))


def choose_disjoint_chunks(
    tokenizer: Any,
    source_records: Sequence[dict[str, str]],
    *,
    max_tokens: int,
    chunks_per_source: int,
    seed: int,
    excluded_seed: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    minimum = max(64, max_tokens - 20)
    for source in source_records:
        candidates = [
            text
            for text in packed_chunks(tokenizer, source["text"], max_tokens)
            if len(tokenizer(text, add_special_tokens=False)["input_ids"]) >= minimum
        ]
        if len(candidates) < 2 * chunks_per_source:
            raise RuntimeError(
                f"{source['name']} needs {2 * chunks_per_source} near-full chunks "
                f"for disjoint sampling, found {len(candidates)}"
            )
        excluded_rng = random.Random(stable_hash(f"{source['name']}:{excluded_seed}"))
        excluded = set(excluded_rng.sample(range(len(candidates)), chunks_per_source))
        available = [index for index in range(len(candidates)) if index not in excluded]
        rng = random.Random(stable_hash(f"{source['name']}:{seed}"))
        indices = sorted(rng.sample(available, chunks_per_source))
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


@torch.no_grad()
def native_output_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    *,
    window: int,
    skip: int,
    batch_size: int,
) -> tuple[dict[int, float], dict[int, float]]:
    model_ids = ids.to(backend.device).unsqueeze(0)
    full_logits = backend.model(input_ids=model_ids, use_cache=False).logits[0].detach().cpu().float()
    kl_damage: dict[int, float] = {}
    nll_damage: dict[int, float] = {}
    for batch_start in range(0, len(edges), batch_size):
        batch_edges = list(edges[batch_start : batch_start + batch_size])
        reset_ids = torch.stack(
            [ids[edge + 1 : edge + 1 + window] for edge in batch_edges]
        ).to(backend.device)
        position_ids = torch.stack(
            [torch.arange(edge + 1, edge + 1 + window) for edge in batch_edges]
        ).to(backend.device)
        reset_logits = backend.model(
            input_ids=reset_ids,
            position_ids=position_ids,
            use_cache=False,
        ).logits.detach().cpu().float()
        reset_targets = reset_ids.detach().cpu()
        for row, edge in enumerate(batch_edges):
            start = edge + 1
            full_slice = full_logits[start + skip : start + window - 1]
            reset_slice = reset_logits[row, skip : window - 1]
            full_log_prob = F.log_softmax(full_slice, dim=-1)
            reset_log_prob = F.log_softmax(reset_slice, dim=-1)
            kl = F.kl_div(
                reset_log_prob,
                full_log_prob,
                reduction="none",
                log_target=True,
            ).sum(dim=-1)
            targets = reset_targets[row, skip + 1 :]
            full_nll = F.cross_entropy(full_slice, targets, reduction="none")
            reset_nll = F.cross_entropy(reset_slice, targets, reduction="none")
            kl_damage[edge] = float(kl.mean().item())
            nll_damage[edge] = float((reset_nll - full_nll).mean().item())
    return kl_damage, nll_damage


@torch.no_grad()
def score_document(
    backend: HFHiddenBackend,
    chunk: TextChunk,
    args: argparse.Namespace,
    layer: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids, offsets = encode_with_offsets(backend, chunk.text)
    if len(ids) > int(args.max_tokens):
        ids = ids[: int(args.max_tokens)]
        offsets = offsets[: int(args.max_tokens)]
    token_count = int(ids.numel())
    full_hidden = backend.hidden_for_ids(ids, layer=layer)
    rr = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=layer,
            reset_window_tokens=int(args.window),
            reset_skip_first=int(args.skip),
            reset_batch_size=int(args.batch_size),
            require_full_window=True,
            position_mode=str(args.rr_position_mode),
        ),
    )
    valid_edges = [
        edge
        for edge, valid in enumerate(rr.valid)
        if valid and edge + 1 >= int(args.min_tokens)
        and (
            str(getattr(args, "edge_mode", "all")) == "all"
            or is_word_boundary(chunk.text, offsets, edge)
        )
    ]
    if not valid_edges:
        raise RuntimeError(f"no valid candidate edges for {chunk.doc_id}")
    kl_damage, nll_damage = native_output_damage(
        backend,
        ids,
        valid_edges,
        window=int(args.window),
        skip=int(args.skip),
        batch_size=int(args.batch_size),
    )
    attention_scores = attention_isolation_scores(
        backend,
        ids,
        valid_edges,
        layer=layer,
        window=int(args.window),
        skip=int(args.skip),
    )
    hidden = full_hidden[0] if full_hidden.dim() == 3 else full_hidden
    embeddings = backend.model.get_input_embeddings()(ids.to(backend.device)).detach().cpu().float()
    full_nll = next_token_nll(backend, ids)
    window_surprisal = mean_window_surprisal_scores(
        full_nll,
        valid_edges,
        window=int(args.window),
        skip=int(args.skip),
    )
    ppl_minimum = ppl_minimum_scores(chunk.text, offsets, full_nll, valid_edges)
    atom_count = atom_count_for(
        token_count,
        int(args.target_tokens),
        int(args.min_tokens),
        int(args.max_atom_tokens),
    )
    ideal_cuts = [round(index * token_count / atom_count) for index in range(1, atom_count)]
    method_scores: dict[str, dict[int, float]] = {method: {} for method in METHODS}
    baseline_window = int(args.baseline_window)
    for edge in valid_edges:
        boundary = edge + 1
        left_embedding = embeddings[max(0, boundary - baseline_window) : boundary].mean(dim=0)
        right_embedding = embeddings[
            boundary : min(token_count, boundary + baseline_window)
        ].mean(dim=0)
        _, _, labels = local_features(chunk.text, offsets, edge)
        method_scores["right_reset"][edge] = float(rr.strength[edge])
        method_scores["output_kl_oracle"][edge] = -kl_damage[edge]
        method_scores["output_nll_invariance"][edge] = -nll_damage[edge]
        method_scores["attention_isolation"][edge] = attention_scores[edge]
        method_scores["boundary_surprisal"][edge] = float(full_nll[edge])
        method_scores["window_surprisal"][edge] = window_surprisal[edge]
        method_scores["ppl_minimum"][edge] = ppl_minimum[edge]
        method_scores["residual_jump"][edge] = cosine_distance(hidden[edge], hidden[edge + 1])
        method_scores["embedding_jump"][edge] = cosine_distance(left_embedding, right_embedding)
        method_scores["punctuation"][edge] = float(labels["punctuation"])
        method_scores["sentence"][edge] = float(labels["sentence"])
        method_scores["fixed_grid"][edge] = -float(
            min(abs(boundary - cut) for cut in ideal_cuts)
        )
        method_scores["random_seeded"][edge] = random.Random(
            stable_hash(f"native:{chunk.doc_id}:{edge}:{args.seed}")
        ).random()

    rows = []
    for method in METHODS:
        spans = method_segments(
            method=method,
            token_count=token_count,
            scores=method_scores[method],
            atom_count=atom_count,
            min_tokens=int(args.min_tokens),
            max_tokens=int(args.max_atom_tokens),
            target_tokens=int(args.target_tokens),
            length_penalty=float(args.length_penalty),
        )
        selected = {end - 1 for _, end in spans[:-1]}
        internal = [edge for edge in valid_edges if edge not in selected]
        selected_kl = [kl_damage[edge] for edge in selected]
        internal_kl = [kl_damage[edge] for edge in internal]
        selected_nll = [nll_damage[edge] for edge in selected]
        internal_nll = [nll_damage[edge] for edge in internal]
        rows.append(
            {
                "source": chunk.source,
                "kind": chunk.kind,
                "doc_id": chunk.doc_id,
                "method": method,
                "tokens": token_count,
                "atom_count": atom_count,
                "cut_count": len(selected),
                "mean_selected_kl": statistics.fmean(selected_kl),
                "mean_internal_kl": statistics.fmean(internal_kl),
                "kl_separation_margin": (
                    statistics.fmean(internal_kl) - statistics.fmean(selected_kl)
                ),
                "mean_selected_nll_delta": statistics.fmean(selected_nll),
                "mean_internal_nll_delta": statistics.fmean(internal_nll),
                "nll_separation_margin": (
                    statistics.fmean(internal_nll) - statistics.fmean(selected_nll)
                ),
                "selected_edges": json.dumps(sorted(selected)),
                "spans": json.dumps(spans),
            }
        )
    oracle_margin = next(
        float(row["kl_separation_margin"])
        for row in rows
        if row["method"] == "output_kl_oracle"
    )
    for row in rows:
        if oracle_margin + 1.0e-8 < float(row["kl_separation_margin"]):
            raise AssertionError(
                "raw output-KL oracle is not an upper bound for "
                f"{chunk.doc_id}: {row['method']} exceeds it"
            )
    return rows, {
        "source": chunk.source,
        "kind": chunk.kind,
        "doc_id": chunk.doc_id,
        "tokens": token_count,
        "candidate_edges": len(valid_edges),
        "atom_count": atom_count,
        "mean_edge_kl": statistics.fmean(kl_damage.values()),
        "mean_edge_nll_delta": statistics.fmean(nll_damage.values()),
    }


def best_comparator_delta_ci(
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
            for method in COMPARISON_METHODS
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
        kl_by_doc = {str(row["doc_id"]): float(row["kl_separation_margin"]) for row in local}
        nll_by_doc = {str(row["doc_id"]): float(row["nll_separation_margin"]) for row in local}
        margins[method] = kl_by_doc
        kl_low, kl_high = cluster_bootstrap(
            kl_by_doc,
            source_by_doc,
            samples=bootstrap_samples,
            seed=seed + index,
        )
        nll_low, nll_high = cluster_bootstrap(
            nll_by_doc,
            source_by_doc,
            samples=bootstrap_samples,
            seed=seed + 100 + index,
        )
        summary.append(
            {
                "method": method,
                "documents": len(local),
                "mean_kl_margin": statistics.fmean(kl_by_doc.values()),
                "kl_ci_low": kl_low,
                "kl_ci_high": kl_high,
                "mean_selected_kl": statistics.fmean(float(row["mean_selected_kl"]) for row in local),
                "mean_nll_margin": statistics.fmean(nll_by_doc.values()),
                "nll_ci_low": nll_low,
                "nll_ci_high": nll_high,
                "mean_selected_nll_delta": statistics.fmean(
                    float(row["mean_selected_nll_delta"]) for row in local
                ),
            }
        )
    rr = next(row for row in summary if row["method"] == "right_reset")
    oracle = next(row for row in summary if row["method"] == "output_kl_oracle")
    comparators = [
        row
        for row in summary
        if row["method"] in COMPARISON_METHODS and row["method"] != "right_reset"
    ]
    best = max(comparators, key=lambda row: float(row["mean_kl_margin"]))
    best_name = str(best["method"])
    delta_low, delta_high = best_comparator_delta_ci(
        margins,
        source_by_doc,
        samples=bootstrap_samples,
        seed=seed + 1000,
    )
    source_margins = {}
    source_deltas = {}
    for source in sorted(set(source_by_doc.values())):
        docs = [doc for doc, value in source_by_doc.items() if value == source]
        source_margins[source] = statistics.fmean(margins["right_reset"][doc] for doc in docs)
        source_deltas[source] = statistics.fmean(
            margins["right_reset"][doc] - margins[best_name][doc] for doc in docs
        )
    required = math.ceil(0.8 * len(source_margins))
    assessment = {
        "primary_metric": "mean per-document native output-KL atom separation margin",
        "right_reset": float(rr["mean_kl_margin"]),
        "right_reset_ci": [float(rr["kl_ci_low"]), float(rr["kl_ci_high"])],
        "right_reset_nll_margin": float(rr["mean_nll_margin"]),
        "right_reset_nll_ci": [float(rr["nll_ci_low"]), float(rr["nll_ci_high"])],
        "best_comparator": best_name,
        "best_comparator_value": float(best["mean_kl_margin"]),
        "paired_delta": float(rr["mean_kl_margin"]) - float(best["mean_kl_margin"]),
        "selection_adjusted_delta_ci": [delta_low, delta_high],
        "output_kl_oracle_upper_bound": float(oracle["mean_kl_margin"]),
        "fraction_of_oracle_margin": (
            float(rr["mean_kl_margin"]) / float(oracle["mean_kl_margin"])
            if float(oracle["mean_kl_margin"]) != 0.0
            else None
        ),
        "source_margins": source_margins,
        "source_deltas": source_deltas,
        "positive_margin_sources": sum(value > 0.0 for value in source_margins.values()),
        "required_positive_sources": required,
    }
    assessment["passes_frozen_criteria"] = bool(
        assessment["right_reset"] > 0.0
        and assessment["right_reset_ci"][0] > 0.0
        and assessment["paired_delta"] > 0.0
        and assessment["selection_adjusted_delta_ci"][0] > 0.0
        and assessment["positive_margin_sources"] >= required
        and assessment["right_reset_nll_margin"] > 0.0
    )
    return summary, assessment


def preregistration(
    args: argparse.Namespace,
    source_records: Sequence[dict[str, str]],
) -> dict[str, Any]:
    return {
        "protocol": "right_reset_native_atoms.v3",
        "status": "configuration_frozen_before_this_run",
        "claim": (
            "At matched atom count and length constraints, RR boundaries preserve "
            "same-model output distributions better than non-target comparators."
        ),
        "model": {
            "name": args.model,
            "revision": args.model_revision,
            "layer_depth": args.layer_depth,
            "position_mode": args.rr_position_mode,
            "window": args.window,
            "skip": args.skip,
        },
        "sampling": {
            "sources": [
                {key: value for key, value in source.items() if key != "text"}
                for source in source_records
            ],
            "chunks_per_source": args.chunks_per_source,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "excluded_seed": args.excluded_seed,
            "disjoint_from_cross_model_chunks": True,
        },
        "segmentation": {
            "fixed_atom_count": "round(tokens / target), clipped to feasible range",
            "min_tokens": args.min_tokens,
            "max_atom_tokens": args.max_atom_tokens,
            "target_tokens": args.target_tokens,
            "length_penalty": args.length_penalty,
            "common_valid_edge_mask": True,
            "within_document_percentiles": True,
            **({"edge_mode": args.edge_mode} if args.edge_mode != "all" else {}),
        },
        "methods": list(METHODS),
        "comparison_methods": list(COMPARISON_METHODS),
        "oracle_policy": (
            "output_kl_oracle optimizes raw negative output KL with zero soft length "
            "penalty and only the shared hard count/length constraints; it is a literal "
            "primary-target upper bound and is excluded from the RR superiority test"
        ),
        "primary_target": (
            "KL(full-context next-token distribution || reset next-token distribution), "
            "averaged over the held suffix window"
        ),
        "secondary_target": "observed-token reset NLL minus full-context NLL",
        "primary_metric": (
            "mean per-document [mean internal-edge KL damage minus mean selected-cut KL damage]"
        ),
        "inference": (
            "source-cluster bootstrap; strongest comparator selected inside each replicate"
        ),
        "success_criteria": {
            "rr_kl_margin_and_ci_above_zero": True,
            "rr_above_strongest_non_target_comparator": True,
            "selection_adjusted_delta_ci_above_zero": True,
            "positive_source_fraction_at_least": 0.8,
            "rr_nll_margin_above_zero": True,
        },
        "prior_disclosure": (
            "Earlier same-model RR experiments were positive. This replication protocol "
            "adds likelihood-based prior-art comparators after literature review and is "
            "not an untouched confirmatory test. Version 3 also corrects an audit finding: "
            "the earlier target-aware reference used percentile calibration and a soft "
            "length prior, so it was not a literal upper bound. RR and non-oracle method "
            "selection are unchanged. Each model configuration is frozen before that model "
            "is scored; failures are retained."
        ),
    }


def write_report(
    path: Path,
    payload: dict[str, Any],
    summary: Sequence[dict[str, Any]],
) -> None:
    assessment = payload["assessment"]
    lines = [
        "# Same-model causal atom benchmark",
        "",
        f"- Model: `{payload['model']['name']}` at layer `{payload['model']['layer']}`",
        f"- Documents: `{payload['documents']}` from `{payload['sources']}` sources",
        f"- Frozen criteria passed: `{assessment['passes_frozen_criteria']}`",
        "",
        "| Method | KL margin | 95% CI | Selected KL | NLL margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda value: float(value["mean_kl_margin"]), reverse=True):
        label = f"{row['method']} (target oracle)" if row["method"] == "output_kl_oracle" else row["method"]
        lines.append(
            f"| `{label}` | {row['mean_kl_margin']:.5f} | "
            f"[{row['kl_ci_low']:.5f}, {row['kl_ci_high']:.5f}] | "
            f"{row['mean_selected_kl']:.5f} | {row['mean_nll_margin']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen assessment",
            "",
            f"- RR KL margin: `{assessment['right_reset']:.5f}`; CI "
            f"`{assessment['right_reset_ci']}`",
            f"- Strongest non-target comparator: `{assessment['best_comparator']}` at "
            f"`{assessment['best_comparator_value']:.5f}`",
            f"- RR gain: `{assessment['paired_delta']:.5f}`; adjusted CI "
            f"`{assessment['selection_adjusted_delta_ci']}`",
            f"- Output-KL oracle upper bound: `{assessment['output_kl_oracle_upper_bound']:.5f}`",
            f"- RR fraction of oracle margin: `{assessment['fraction_of_oracle_margin']}`",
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
    if int(args.skip) < 0 or int(args.window) <= int(args.skip) + 1:
        raise ValueError("window must exceed non-negative skip + 1")
    if not 1 <= int(args.min_tokens) <= int(args.target_tokens) <= int(args.max_atom_tokens):
        raise ValueError("atom lengths must satisfy min <= target <= max")
    if int(args.max_tokens) < 3 * int(args.target_tokens):
        raise ValueError("max_tokens must accommodate at least three target atoms")
    if int(args.batch_size) < 1 or int(args.bootstrap_samples) < 1:
        raise ValueError("batch_size and bootstrap_samples must be positive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/causal_atoms"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/native_atom_qwen3"))
    parser.add_argument("--max-sources", type=int, default=len(SOURCES))
    parser.add_argument("--chunks-per-source", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument(
        "--rr-position-mode",
        choices=["preserve", "reindex"],
        default="preserve",
    )
    parser.add_argument("--min-tokens", type=int, default=16)
    parser.add_argument("--max-atom-tokens", type=int, default=48)
    parser.add_argument("--target-tokens", type=int, default=32)
    parser.add_argument("--length-penalty", type=float, default=0.10)
    parser.add_argument("--baseline-window", type=int, default=8)
    parser.add_argument("--edge-mode", choices=["all", "word"], default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--excluded-seed", type=int, default=20260710)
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
    backend = HFHiddenBackend.load(
        args.model,
        revision=args.model_revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    layers = model_num_hidden_layers(backend.model)
    layer = max(1, min(layers, int(round(layers * float(args.layer_depth)))))
    chunks = choose_disjoint_chunks(
        backend.tokenizer,
        source_records,
        max_tokens=int(args.max_tokens),
        chunks_per_source=int(args.chunks_per_source),
        seed=int(args.seed),
        excluded_seed=int(args.excluded_seed),
    )
    rows = []
    metadata = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"[{index}/{len(chunks)}] {chunk.doc_id}", flush=True)
        local_rows, local_metadata = score_document(backend, chunk, args, layer)
        rows.extend(local_rows)
        metadata.append(local_metadata)
    summary, assessment = summarize(
        rows,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    payload = {
        "format": "right_reset_native_atoms.v1",
        "documents": len(chunks),
        "sources": len(source_records),
        "model": {
            "name": args.model,
            "revision": args.model_revision,
            "layer": layer,
            "dtype": backend.model_dtype,
        },
        "document_metadata": metadata,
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
                "model": args.model,
                "documents": len(chunks),
                "passes": assessment["passes_frozen_criteria"],
                "seconds": payload["seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
