"""Decouple RR scoring-window length from output-KL evaluation horizon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

from experiments.run_causal_atom_benchmark import (
    SOURCES,
    atom_count_for,
    cluster_bootstrap,
    encode_with_offsets,
)
from experiments.run_cut_damage import fetch_sources, write_csv
from experiments.run_native_atom_benchmark import (
    choose_disjoint_chunks,
    method_segments,
    native_output_damage,
)
from right_reset_atomizer.hidden import HFHiddenBackend, model_num_hidden_layers
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


MODEL = "Qwen/Qwen3.5-4B-Base"
MODEL_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"


def parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(dict.fromkeys(int(item.strip()) for item in str(value).split(",") if item.strip()))
    if not values or any(item < 3 for item in values):
        raise argparse.ArgumentTypeError("window lists must contain integers of at least 3")
    return values


def selected_edges(
    *,
    token_count: int,
    scores: dict[int, float],
    atom_count: int,
    args: argparse.Namespace,
    exact_target: bool = False,
) -> set[int]:
    spans = method_segments(
        method="output_kl_oracle" if exact_target else "right_reset",
        token_count=token_count,
        scores=scores,
        atom_count=atom_count,
        min_tokens=int(args.min_tokens),
        max_tokens=int(args.max_atom_tokens),
        target_tokens=int(args.target_tokens),
        length_penalty=float(args.length_penalty),
    )
    return {end - 1 for _, end in spans[:-1]}


def separation_margin(damage: dict[int, float], cuts: set[int]) -> float:
    internal = [value for edge, value in damage.items() if edge not in cuts]
    selected = [damage[edge] for edge in cuts]
    if not internal or not selected:
        raise RuntimeError("segmentation does not define selected and internal candidate edges")
    return float(statistics.fmean(internal) - statistics.fmean(selected))


def score_document(
    backend: HFHiddenBackend,
    chunk: Any,
    args: argparse.Namespace,
    layer: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids, offsets = encode_with_offsets(backend, chunk.text)
    if len(ids) > int(args.max_tokens):
        ids = ids[: int(args.max_tokens)]
        offsets = offsets[: int(args.max_tokens)]
    token_count = int(ids.numel())
    common_window = int(args.common_eligibility_window)
    common_edges = [
        edge
        for edge in range(token_count - 1)
        if edge + 1 >= int(args.min_tokens)
        and token_count - (edge + 1) >= common_window
    ]
    if not common_edges:
        raise RuntimeError(f"no common eligible edges for {chunk.doc_id}")

    full_hidden = backend.hidden_for_ids(ids, layer=layer)
    atom_count = atom_count_for(
        token_count,
        int(args.target_tokens),
        int(args.min_tokens),
        int(args.max_atom_tokens),
    )
    rr_cuts: dict[int, set[int]] = {}
    for window in args.score_windows:
        rr = right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=full_hidden,
            config=RightResetConfig(
                layer=layer,
                reset_window_tokens=int(window),
                reset_skip_first=int(args.skip),
                reset_batch_size=int(args.rr_batch_size),
                require_full_window=True,
                position_mode=str(args.rr_position_mode),
            ),
        )
        scores = {edge: float(rr.strength[edge]) for edge in common_edges}
        rr_cuts[int(window)] = selected_edges(
            token_count=token_count,
            scores=scores,
            atom_count=atom_count,
            args=args,
        )

    rows: list[dict[str, Any]] = []
    evaluation_metadata = []
    for evaluation_window in args.evaluation_windows:
        kl_damage, nll_damage = native_output_damage(
            backend,
            ids,
            common_edges,
            window=int(evaluation_window),
            skip=int(args.skip),
            batch_size=int(args.output_batch_size),
        )
        oracle_cuts = selected_edges(
            token_count=token_count,
            scores={edge: -value for edge, value in kl_damage.items()},
            atom_count=atom_count,
            args=args,
            exact_target=True,
        )
        nll_cuts = selected_edges(
            token_count=token_count,
            scores={edge: -value for edge, value in nll_damage.items()},
            atom_count=atom_count,
            args=args,
        )
        oracle_margin = separation_margin(kl_damage, oracle_cuts)
        nll_margin = separation_margin(kl_damage, nll_cuts)
        evaluation_metadata.append(
            {
                "evaluation_window": int(evaluation_window),
                "mean_edge_kl": statistics.fmean(kl_damage.values()),
                "oracle_margin": oracle_margin,
                "nll_margin": nll_margin,
            }
        )
        for score_window in args.score_windows:
            rr_margin = separation_margin(kl_damage, rr_cuts[int(score_window)])
            if oracle_margin + 1.0e-8 < max(rr_margin, nll_margin):
                raise AssertionError(
                    f"raw output-KL oracle is not an upper bound for {chunk.doc_id} "
                    f"at evaluation window {evaluation_window}"
                )
            rows.append(
                {
                    "source": chunk.source,
                    "kind": chunk.kind,
                    "doc_id": chunk.doc_id,
                    "tokens": token_count,
                    "atom_count": atom_count,
                    "candidate_edges": len(common_edges),
                    "score_window": int(score_window),
                    "evaluation_window": int(evaluation_window),
                    "rr_kl_margin": rr_margin,
                    "oracle_kl_margin": oracle_margin,
                    "nll_kl_margin": nll_margin,
                    "rr_minus_nll": rr_margin - nll_margin,
                    "rr_fraction_of_oracle": (
                        rr_margin / oracle_margin if oracle_margin != 0.0 else None
                    ),
                    "selected_edges": json.dumps(sorted(rr_cuts[int(score_window)])),
                }
            )
    return rows, {
        "source": chunk.source,
        "kind": chunk.kind,
        "doc_id": chunk.doc_id,
        "tokens": token_count,
        "atom_count": atom_count,
        "candidate_edges": len(common_edges),
        "evaluation": evaluation_metadata,
    }


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    output = []
    for score_window in sorted({int(row["score_window"]) for row in rows}):
        for evaluation_window in sorted({int(row["evaluation_window"]) for row in rows}):
            local = [
                row
                for row in rows
                if int(row["score_window"]) == score_window
                and int(row["evaluation_window"]) == evaluation_window
            ]
            source_by_doc = {str(row["doc_id"]): str(row["source"]) for row in local}
            rr_by_doc = {str(row["doc_id"]): float(row["rr_kl_margin"]) for row in local}
            delta_by_doc = {str(row["doc_id"]): float(row["rr_minus_nll"]) for row in local}
            rr_low, rr_high = cluster_bootstrap(
                rr_by_doc,
                source_by_doc,
                samples=bootstrap_samples,
                seed=seed + score_window * 1000 + evaluation_window,
            )
            delta_low, delta_high = cluster_bootstrap(
                delta_by_doc,
                source_by_doc,
                samples=bootstrap_samples,
                seed=seed + 1_000_000 + score_window * 1000 + evaluation_window,
            )
            rr_mean = statistics.fmean(rr_by_doc.values())
            oracle_mean = statistics.fmean(float(row["oracle_kl_margin"]) for row in local)
            nll_mean = statistics.fmean(float(row["nll_kl_margin"]) for row in local)
            source_means = {
                source: statistics.fmean(
                    float(row["rr_kl_margin"])
                    for row in local
                    if str(row["source"]) == source
                )
                for source in sorted(set(source_by_doc.values()))
            }
            output.append(
                {
                    "score_window": score_window,
                    "evaluation_window": evaluation_window,
                    "documents": len(local),
                    "sources": len(source_means),
                    "rr_kl_margin": rr_mean,
                    "rr_ci_low": rr_low,
                    "rr_ci_high": rr_high,
                    "oracle_kl_margin": oracle_mean,
                    "rr_fraction_of_oracle": rr_mean / oracle_mean if oracle_mean else None,
                    "nll_kl_margin": nll_mean,
                    "rr_minus_nll": rr_mean - nll_mean,
                    "rr_minus_nll_ci_low": delta_low,
                    "rr_minus_nll_ci_high": delta_high,
                    "positive_sources": sum(value > 0.0 for value in source_means.values()),
                }
            )
    return output


def preregistration(args: argparse.Namespace, sources: Sequence[dict[str, str]]) -> dict[str, Any]:
    return {
        "protocol": "right_reset_window_matrix.v2",
        "status": "frozen_before_model_scoring",
        "purpose": (
            "Separate the effect of RR scoring-window length from the output-KL "
            "evaluation horizon using a common candidate-edge set."
        ),
        "model": {
            "name": args.model,
            "revision": args.model_revision,
            "layer_depth": args.layer_depth,
        },
        "windows": {
            "score": list(args.score_windows),
            "evaluation": list(args.evaluation_windows),
            "common_eligibility": args.common_eligibility_window,
            "skip": args.skip,
        },
        "sampling": {
            "sources": [{key: value for key, value in row.items() if key != "text"} for row in sources],
            "chunks_per_source": args.chunks_per_source,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "excluded_seed": args.excluded_seed,
        },
        "segmentation": {
            "target_tokens": args.target_tokens,
            "min_tokens": args.min_tokens,
            "max_atom_tokens": args.max_atom_tokens,
            "length_penalty": args.length_penalty,
            "fixed_count": True,
            "common_valid_edge_mask": True,
            "within_document_percentiles": True,
        },
        "inference": "10,000-replicate source-cluster bootstrap for every matrix cell",
        "disclosure": (
            "The earlier coupled 12/24/36-token sweep showed rising oracle fraction. "
            "Version 1 of this matrix was interrupted after five documents were scored "
            "but before results were summarized or inspected, when an audit found that "
            "the percentile-calibrated target reference was not a literal upper bound. "
            "Version 2 changes only the oracle: it minimizes raw KL under the hard "
            "count/length constraints with no soft length penalty. RR scores, documents, "
            "windows, candidate edges, and all non-oracle segmentations remain frozen."
        ),
    }


def write_report(path: Path, summary: Sequence[dict[str, Any]]) -> None:
    evaluation_windows = sorted({int(row["evaluation_window"]) for row in summary})
    lines = [
        "# Decoupled RR scoring/evaluation-window matrix",
        "",
        "Each entry is RR's fraction of the exact output-KL oracle margin. All cells use "
        "the same documents, candidate edges, chunk count, and length constraints.",
        "",
        "| Score window | " + " | ".join(f"Eval {value}" for value in evaluation_windows) + " |",
        "|---:|" + "---:|" * len(evaluation_windows),
    ]
    for score_window in sorted({int(row["score_window"]) for row in summary}):
        local = {int(row["evaluation_window"]): row for row in summary if int(row["score_window"]) == score_window}
        lines.append(
            f"| {score_window} | "
            + " | ".join(f"{float(local[value]['rr_fraction_of_oracle']):.3f}" for value in evaluation_windows)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Complete cell estimates",
            "",
            "| Score | Eval | RR margin [95% CI] | Oracle fraction | RR - NLL [95% CI] | Sources |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            f"| {row['score_window']} | {row['evaluation_window']} | "
            f"{row['rr_kl_margin']:.4f} [{row['rr_ci_low']:.4f}, {row['rr_ci_high']:.4f}] | "
            f"{row['rr_fraction_of_oracle']:.3f} | {row['rr_minus_nll']:.4f} "
            f"[{row['rr_minus_nll_ci_low']:.4f}, {row['rr_minus_nll_ci_high']:.4f}] | "
            f"{row['positive_sources']}/{row['sources']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_args(args: argparse.Namespace) -> None:
    if not 2 <= int(args.max_sources) <= len(SOURCES):
        raise ValueError(f"max_sources must be in [2, {len(SOURCES)}]")
    if not 0.0 < float(args.layer_depth) <= 1.0:
        raise ValueError("layer_depth must be in (0, 1]")
    if int(args.skip) < 0 or any(window <= int(args.skip) + 1 for window in (*args.score_windows, *args.evaluation_windows)):
        raise ValueError("every window must exceed skip + 1")
    if int(args.common_eligibility_window) < max(*args.score_windows, *args.evaluation_windows):
        raise ValueError("common eligibility window must cover every score and evaluation window")
    if not 1 <= int(args.min_tokens) <= int(args.target_tokens) <= int(args.max_atom_tokens):
        raise ValueError("atom lengths must satisfy min <= target <= max")
    if int(args.max_atom_tokens) < int(args.common_eligibility_window):
        raise ValueError("max atom length must accommodate the common right window")
    if int(args.max_tokens) < 3 * int(args.target_tokens):
        raise ValueError("max_tokens must accommodate at least three target atoms")
    if min(int(args.rr_batch_size), int(args.output_batch_size), int(args.bootstrap_samples)) < 1:
        raise ValueError("batch sizes and bootstrap samples must be positive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/causal_atoms"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/native_window_matrix_qwen3_5_4b"))
    parser.add_argument("--max-sources", type=int, default=len(SOURCES))
    parser.add_argument("--chunks-per-source", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--score-windows", type=parse_ints, default=parse_ints("12,24,36,48,64,96"))
    parser.add_argument("--evaluation-windows", type=parse_ints, default=parse_ints("12,24,36,48,64,96"))
    parser.add_argument("--common-eligibility-window", type=int, default=96)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--rr-position-mode", choices=["preserve", "reindex"], default="preserve")
    parser.add_argument("--min-tokens", type=int, default=48)
    parser.add_argument("--target-tokens", type=int, default=96)
    parser.add_argument("--max-atom-tokens", type=int, default=144)
    parser.add_argument("--length-penalty", type=float, default=0.10)
    parser.add_argument("--rr-batch-size", type=int, default=4)
    parser.add_argument("--output-batch-size", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--excluded-seed", type=int, default=20260710)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = fetch_sources(args.cache_dir, SOURCES[: int(args.max_sources)])
    frozen = preregistration(args, sources)
    preregistration_path = args.output_dir / "preregistration.json"
    if preregistration_path.exists():
        if json.loads(preregistration_path.read_text(encoding="utf-8")) != frozen:
            raise RuntimeError("existing preregistration does not match this configuration")
    else:
        preregistration_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")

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
        sources,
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
    summary = summarize(rows, bootstrap_samples=int(args.bootstrap_samples), seed=int(args.seed))
    payload = {
        "format": "right_reset_window_matrix.v2",
        "documents": len(chunks),
        "sources": len(sources),
        "model": {
            "name": args.model,
            "revision": args.model_revision,
            "layer": layer,
            "dtype": backend.model_dtype,
        },
        "config": {
            key: list(value) if isinstance(value, tuple) else str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "document_metadata": metadata,
        "summary": summary,
        "seconds": float(time.perf_counter() - started),
    }
    write_csv(args.output_dir / "document_cells.csv", rows)
    write_csv(args.output_dir / "window_matrix.csv", summary)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "report.md", summary)
    print(json.dumps({"output_dir": str(args.output_dir), "documents": len(chunks), "seconds": payload["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
