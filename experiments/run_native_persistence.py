"""Test whether local RR boundaries predict later, disjoint prefix-removal damage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from experiments.run_causal_atom_benchmark import (
    SOURCES,
    atom_count_for,
    attention_isolation_scores,
    cluster_bootstrap,
    encode_with_offsets,
)
from experiments.run_cut_damage import (
    cosine_distance,
    fetch_sources,
    local_features,
    next_token_nll,
    stable_hash,
    write_csv,
)
from experiments.run_native_atom_benchmark import (
    choose_disjoint_chunks,
    mean_window_surprisal_scores,
    method_segments,
)
from right_reset_atomizer.hidden import HFHiddenBackend, model_num_hidden_layers
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


MODEL = "Qwen/Qwen3.5-4B-Base"
MODEL_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
PROTOCOL = Path(__file__).with_name("native_persistence_protocol_v1.json")
METHODS = (
    "right_reset",
    "local_counterfactual_nll",
    "attention_isolation",
    "window_surprisal",
    "residual_jump",
    "sentence",
    "fixed_grid",
    "random_seeded",
    "disjoint_kl_oracle",
)


def prediction_range(*, score_window: int, evaluation_window: int) -> range:
    """Prediction positions strictly after the local scoring window."""

    if int(score_window) < 2 or int(evaluation_window) <= int(score_window) + 1:
        raise ValueError("evaluation_window must extend beyond score_window + 1")
    return range(int(score_window), int(evaluation_window) - 1)


@torch.no_grad()
def local_and_disjoint_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    *,
    score_window: int,
    evaluation_window: int,
    skip: int,
    batch_size: int,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Return local NLL damage and later disjoint KL/NLL damage per edge."""

    if int(skip) < 0 or int(skip) >= int(score_window) - 1:
        raise ValueError("skip must leave a local next-token target")
    tail_positions = prediction_range(
        score_window=int(score_window), evaluation_window=int(evaluation_window)
    )
    model_ids = ids.to(backend.device).unsqueeze(0)
    full_logits = backend.model(input_ids=model_ids, use_cache=False).logits[0].detach().cpu().float()
    local_nll: dict[int, float] = {}
    tail_kl: dict[int, float] = {}
    tail_nll: dict[int, float] = {}
    for batch_start in range(0, len(edges), int(batch_size)):
        batch_edges = [int(edge) for edge in edges[batch_start : batch_start + int(batch_size)]]
        reset_ids = torch.stack(
            [ids[edge + 1 : edge + 1 + int(evaluation_window)] for edge in batch_edges]
        ).to(backend.device)
        position_ids = torch.stack(
            [
                torch.arange(edge + 1, edge + 1 + int(evaluation_window))
                for edge in batch_edges
            ]
        ).to(backend.device)
        reset_logits = backend.model(
            input_ids=reset_ids,
            position_ids=position_ids,
            use_cache=False,
        ).logits.detach().cpu().float()
        targets = reset_ids.detach().cpu()
        for row, edge in enumerate(batch_edges):
            start = edge + 1
            local_full = full_logits[start + int(skip) : start + int(score_window) - 1]
            local_reset = reset_logits[row, int(skip) : int(score_window) - 1]
            local_targets = targets[row, int(skip) + 1 : int(score_window)]
            local_nll[edge] = float(
                (
                    F.cross_entropy(local_reset, local_targets, reduction="none")
                    - F.cross_entropy(local_full, local_targets, reduction="none")
                ).mean().item()
            )

            tail_start = tail_positions.start
            tail_stop = tail_positions.stop
            tail_full = full_logits[start + tail_start : start + tail_stop]
            tail_reset = reset_logits[row, tail_start:tail_stop]
            if int(tail_full.size(0)) != len(tail_positions):
                raise AssertionError("disjoint target slice has the wrong length")
            full_log_prob = F.log_softmax(tail_full, dim=-1)
            reset_log_prob = F.log_softmax(tail_reset, dim=-1)
            kl = F.kl_div(
                reset_log_prob,
                full_log_prob,
                reduction="none",
                log_target=True,
            ).sum(dim=-1)
            tail_targets = targets[row, tail_start + 1 : tail_stop + 1]
            nll_delta = (
                F.cross_entropy(tail_reset, tail_targets, reduction="none")
                - F.cross_entropy(tail_full, tail_targets, reduction="none")
            )
            tail_kl[edge] = float(kl.mean().item())
            tail_nll[edge] = float(nll_delta.mean().item())
    return local_nll, tail_kl, tail_nll


def separation_margin(damage: dict[int, float], cuts: set[int]) -> float:
    selected = [damage[edge] for edge in cuts]
    internal = [value for edge, value in damage.items() if edge not in cuts]
    if not selected or not internal:
        raise ValueError("margin requires selected and unselected candidate edges")
    return float(statistics.fmean(internal) - statistics.fmean(selected))


def select_cuts(
    *,
    method: str,
    scores: dict[int, float],
    token_count: int,
    atom_count: int,
    args: argparse.Namespace,
) -> set[int]:
    spans = method_segments(
        method="output_kl_oracle" if method == "disjoint_kl_oracle" else "right_reset",
        token_count=token_count,
        scores=scores,
        atom_count=atom_count,
        min_tokens=int(args.min_tokens),
        max_tokens=int(args.max_atom_tokens),
        target_tokens=int(args.target_tokens),
        length_penalty=float(args.length_penalty),
    )
    return {end - 1 for _, end in spans[:-1]}


@torch.no_grad()
def score_document(
    backend: HFHiddenBackend,
    chunk: Any,
    args: argparse.Namespace,
    layer: int,
) -> list[dict[str, Any]]:
    ids, offsets = encode_with_offsets(backend, chunk.text)
    ids = ids[: int(args.max_tokens)]
    offsets = offsets[: int(args.max_tokens)]
    token_count = int(ids.numel())
    edges = [
        edge
        for edge in range(token_count - 1)
        if edge + 1 >= int(args.min_tokens)
        and token_count - (edge + 1) >= int(args.evaluation_window)
    ]
    if not edges:
        raise RuntimeError(f"no eligible edges for {chunk.doc_id}")

    full_hidden = backend.hidden_for_ids(ids, layer=layer)
    rr = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=layer,
            reset_window_tokens=int(args.score_window),
            reset_skip_first=int(args.skip),
            reset_batch_size=int(args.rr_batch_size),
            require_full_window=True,
            position_mode="preserve",
        ),
        eligible_boundaries=tuple(edge in set(edges) for edge in range(token_count - 1)),
    )
    local_nll, tail_kl, tail_nll = local_and_disjoint_damage(
        backend,
        ids,
        edges,
        score_window=int(args.score_window),
        evaluation_window=int(args.evaluation_window),
        skip=int(args.skip),
        batch_size=int(args.output_batch_size),
    )
    attention = attention_isolation_scores(
        backend,
        ids,
        edges,
        layer=layer,
        window=int(args.score_window),
        skip=int(args.skip),
    )
    full_nll = next_token_nll(backend, ids)
    window_surprisal = mean_window_surprisal_scores(
        full_nll, edges, window=int(args.score_window), skip=int(args.skip)
    )
    hidden = full_hidden[0] if full_hidden.dim() == 3 else full_hidden
    atom_count = atom_count_for(
        token_count,
        int(args.target_tokens),
        int(args.min_tokens),
        int(args.max_atom_tokens),
    )
    ideal = [round(index * token_count / atom_count) for index in range(1, atom_count)]
    scores: dict[str, dict[int, float]] = {method: {} for method in METHODS}
    for edge in edges:
        _, _, labels = local_features(chunk.text, offsets, edge)
        scores["right_reset"][edge] = float(rr.strength[edge])
        scores["local_counterfactual_nll"][edge] = -float(local_nll[edge])
        scores["attention_isolation"][edge] = float(attention[edge])
        scores["window_surprisal"][edge] = float(window_surprisal[edge])
        scores["residual_jump"][edge] = cosine_distance(hidden[edge], hidden[edge + 1])
        scores["sentence"][edge] = float(labels["sentence"])
        scores["fixed_grid"][edge] = -float(
            min(abs(edge + 1 - position) for position in ideal)
        )
        scores["random_seeded"][edge] = random.Random(
            stable_hash(f"persistence:{chunk.doc_id}:{edge}:{args.seed}")
        ).random()
        scores["disjoint_kl_oracle"][edge] = -float(tail_kl[edge])

    rows = []
    for method in METHODS:
        cuts = select_cuts(
            method=method,
            scores=scores[method],
            token_count=token_count,
            atom_count=atom_count,
            args=args,
        )
        rows.append(
            {
                "source": chunk.source,
                "kind": chunk.kind,
                "doc_id": chunk.doc_id,
                "method": method,
                "tokens": token_count,
                "atom_count": atom_count,
                "candidate_edges": len(edges),
                "disjoint_kl_margin": separation_margin(tail_kl, cuts),
                "disjoint_nll_margin": separation_margin(tail_nll, cuts),
                "selected_edges": json.dumps(sorted(cuts)),
            }
        )
    oracle = next(row for row in rows if row["method"] == "disjoint_kl_oracle")
    if any(float(row["disjoint_kl_margin"]) > float(oracle["disjoint_kl_margin"]) + 1e-8 for row in rows):
        raise AssertionError("literal disjoint-KL oracle is not an upper bound")
    return rows


def summarize(
    rows: Sequence[dict[str, Any]], *, bootstrap_samples: int, seed: int
) -> list[dict[str, Any]]:
    source_by_doc = {str(row["doc_id"]): str(row["source"]) for row in rows}
    output = []
    for index, method in enumerate(METHODS):
        local = [row for row in rows if row["method"] == method]
        by_doc = {str(row["doc_id"]): float(row["disjoint_kl_margin"]) for row in local}
        low, high = cluster_bootstrap(
            by_doc,
            source_by_doc,
            samples=int(bootstrap_samples),
            seed=int(seed) + index,
        )
        source_means = {
            source: statistics.fmean(
                value for doc, value in by_doc.items() if source_by_doc[doc] == source
            )
            for source in sorted(set(source_by_doc.values()))
        }
        output.append(
            {
                "method": method,
                "documents": len(local),
                "mean_disjoint_kl_margin": statistics.fmean(by_doc.values()),
                "ci95": [low, high],
                "positive_sources": sum(value > 0 for value in source_means.values()),
                "sources": len(source_means),
                "mean_disjoint_nll_margin": statistics.fmean(
                    float(row["disjoint_nll_margin"]) for row in local
                ),
            }
        )
    return output


def write_report(path: Path, summary: Sequence[dict[str, Any]]) -> None:
    oracle = next(row for row in summary if row["method"] == "disjoint_kl_oracle")
    oracle_margin = float(oracle["mean_disjoint_kl_margin"])
    lines = [
        "# Disjoint-horizon persistence",
        "",
        "Boundaries are selected from the first 24 right-side tokens and evaluated only on later prediction states 25--95.",
        "",
        "| Method | Disjoint KL margin [95% CI] | Oracle fraction | Positive sources | Disjoint NLL margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda item: float(item["mean_disjoint_kl_margin"]), reverse=True):
        fraction = float(row["mean_disjoint_kl_margin"]) / oracle_margin if oracle_margin else float("nan")
        lines.append(
            f"| `{row['method']}` | {row['mean_disjoint_kl_margin']:.6g} "
            f"[{row['ci95'][0]:.6g}, {row['ci95'][1]:.6g}] | {fraction:.3f} | "
            f"{row['positive_sources']}/{row['sources']} | {row['mean_disjoint_nll_margin']:.6g} |"
        )
    rr = next(row for row in summary if row["method"] == "right_reset")
    lines.extend(
        [
            "",
            f"Primary success: **{float(rr['mean_disjoint_kl_margin']) > 0 and float(rr['ci95'][0]) > 0}**.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/causal_atoms"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/native_persistence_qwen3_5_4b"))
    parser.add_argument("--protocol-file", type=Path, default=PROTOCOL)
    parser.add_argument("--max-sources", type=int, default=10)
    parser.add_argument("--chunks-per-source", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--score-window", type=int, default=24)
    parser.add_argument("--evaluation-window", type=int, default=96)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--min-tokens", type=int, default=48)
    parser.add_argument("--target-tokens", type=int, default=96)
    parser.add_argument("--max-atom-tokens", type=int, default=144)
    parser.add_argument("--length-penalty", type=float, default=0.1)
    parser.add_argument("--rr-batch-size", type=int, default=8)
    parser.add_argument("--output-batch-size", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--excluded-seed", type=int, default=20260710)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 2 <= int(args.max_sources) <= len(SOURCES):
        raise ValueError("max_sources is out of range")
    prediction_range(
        score_window=int(args.score_window), evaluation_window=int(args.evaluation_window)
    )
    if not 1 <= int(args.min_tokens) <= int(args.target_tokens) <= int(args.max_atom_tokens):
        raise ValueError("chunk lengths must satisfy min <= target <= max")
    if int(args.max_atom_tokens) < int(args.evaluation_window):
        raise ValueError("maximum chunk length must cover the evaluation window")
    if min(int(args.rr_batch_size), int(args.output_batch_size), int(args.bootstrap_samples)) < 1:
        raise ValueError("batch sizes and bootstrap samples must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_target = args.output_dir / "protocol.json"
    frozen = json.loads(args.protocol_file.read_text(encoding="utf-8"))
    if protocol_target.exists() and json.loads(protocol_target.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("existing protocol does not match")
    protocol_target.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    sources = fetch_sources(args.cache_dir, SOURCES[: int(args.max_sources)])
    backend = HFHiddenBackend.load(
        args.model,
        revision=args.model_revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=bool(args.local_files_only),
    )
    layer_count = model_num_hidden_layers(backend.model)
    layer = max(1, min(layer_count, round(layer_count * float(args.layer_depth))))
    chunks = choose_disjoint_chunks(
        backend.tokenizer,
        sources,
        max_tokens=int(args.max_tokens),
        chunks_per_source=int(args.chunks_per_source),
        seed=int(args.seed),
        excluded_seed=int(args.excluded_seed),
    )
    checkpoint = args.output_dir / "document_methods.jsonl"
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            completed[(str(row["doc_id"]), str(row["method"]))] = row
    started = time.perf_counter()
    for index, chunk in enumerate(chunks, start=1):
        if all((chunk.doc_id, method) in completed for method in METHODS):
            continue
        local_rows = score_document(backend, chunk, args, layer)
        with checkpoint.open("a", encoding="utf-8") as handle:
            for row in local_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                completed[(chunk.doc_id, str(row["method"]))] = row
        print(f"[{index}/{len(chunks)}] {chunk.doc_id}", flush=True)
    rows = [completed[(chunk.doc_id, method)] for chunk in chunks for method in METHODS]
    summary = summarize(
        rows,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    payload = {
        "format": "right_reset_disjoint_horizon.v1",
        "model": args.model,
        "revision": args.model_revision,
        "layer": layer,
        "documents": len(chunks),
        "seconds": time.perf_counter() - started,
        "summary": summary,
    }
    write_csv(args.output_dir / "document_methods.csv", rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(args.output_dir / "report.md", summary)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
