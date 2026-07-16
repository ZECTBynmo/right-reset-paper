"""Evaluate RR under empty, separator, BOS, and short-local-prefix resets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from experiments.run_causal_atom_benchmark import SOURCES, atom_count_for, cluster_bootstrap, encode_with_offsets
from experiments.run_cut_damage import fetch_sources, write_csv
from experiments.run_native_atom_benchmark import choose_disjoint_chunks, method_segments
from right_reset_atomizer.hidden import HFHiddenBackend, model_num_hidden_layers


MODEL = "Qwen/Qwen3-4B-Base"
MODEL_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
PROTOCOL = Path(__file__).with_name("reset_condition_protocol_v1.json")
CONDITIONS = ("empty", "separator", "bos", "local8")


def condition_prefix(
    condition: str,
    *,
    ids: torch.Tensor,
    right_start: int,
    bos_token_id: int | None,
    separator_ids: Sequence[int],
    local_tokens: int,
) -> torch.Tensor | None:
    if condition == "empty":
        return ids.new_empty((0,))
    if condition == "separator":
        if not separator_ids:
            raise ValueError("separator encoding is empty")
        return torch.tensor(separator_ids, dtype=torch.long)
    if condition == "bos":
        return None if bos_token_id is None else torch.tensor([bos_token_id], dtype=torch.long)
    if condition == "local8":
        if right_start < int(local_tokens):
            raise ValueError("candidate edge lacks the requested local prefix")
        return ids[right_start - int(local_tokens) : right_start].clone()
    raise ValueError(f"unknown condition: {condition}")


@torch.no_grad()
def condition_scores_and_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    full_hidden: torch.Tensor,
    full_logits: torch.Tensor,
    edges: Sequence[int],
    *,
    condition: str,
    layer: int,
    window: int,
    skip: int,
    batch_size: int,
    local_tokens: int,
) -> tuple[dict[int, float], dict[int, float]] | None:
    separator_ids = backend.tokenizer.encode("\n\n", add_special_tokens=False)
    prefixes = [
        condition_prefix(
            condition,
            ids=ids,
            right_start=int(edge) + 1,
            bos_token_id=backend.tokenizer.bos_token_id,
            separator_ids=separator_ids,
            local_tokens=int(local_tokens),
        )
        for edge in edges
    ]
    if any(prefix is None for prefix in prefixes):
        return None
    typed_prefixes = [prefix for prefix in prefixes if prefix is not None]
    prefix_length = int(typed_prefixes[0].numel())
    if any(int(prefix.numel()) != prefix_length for prefix in typed_prefixes):
        raise ValueError("condition prefixes must have equal lengths")
    full = full_hidden[0] if full_hidden.dim() == 3 else full_hidden
    scores: dict[int, float] = {}
    damage: dict[int, float] = {}
    for batch_start in range(0, len(edges), int(batch_size)):
        batch_edges = [int(edge) for edge in edges[batch_start : batch_start + int(batch_size)]]
        batch_prefixes = typed_prefixes[batch_start : batch_start + int(batch_size)]
        rows = []
        positions = []
        for edge, prefix in zip(batch_edges, batch_prefixes):
            right_start = edge + 1
            right = ids[right_start : right_start + int(window)]
            rows.append(torch.cat((prefix, right)))
            prefix_positions = torch.arange(
                right_start - prefix_length, right_start, dtype=torch.long
            )
            right_positions = torch.arange(
                right_start, right_start + int(window), dtype=torch.long
            )
            positions.append(torch.cat((prefix_positions, right_positions)))
        batch_ids = torch.stack(rows).to(backend.device)
        position_ids = torch.stack(positions).to(backend.device)
        reset_hidden = backend.hidden_for_ids(
            batch_ids,
            layer=int(layer),
            position_ids=position_ids,
        ).detach().cpu().float()
        reset_logits = backend.model(
            input_ids=batch_ids,
            position_ids=position_ids,
            use_cache=False,
        ).logits.detach().cpu().float()
        for row, edge in enumerate(batch_edges):
            right_start = edge + 1
            reference_hidden = full[right_start : right_start + int(window)].detach().cpu().float()
            local_hidden = reset_hidden[row, prefix_length : prefix_length + int(window)]
            similarity = F.cosine_similarity(reference_hidden, local_hidden, dim=-1)
            scores[edge] = float(similarity[int(skip) :].mean().item())

            reference_logits = full_logits[
                right_start + int(skip) : right_start + int(window) - 1
            ]
            local_logits = reset_logits[
                row,
                prefix_length + int(skip) : prefix_length + int(window) - 1,
            ]
            reference_log_prob = F.log_softmax(reference_logits, dim=-1)
            local_log_prob = F.log_softmax(local_logits, dim=-1)
            kl = F.kl_div(
                local_log_prob,
                reference_log_prob,
                reduction="none",
                log_target=True,
            ).sum(dim=-1)
            damage[edge] = float(kl.mean().item())
    return scores, damage


def margin(damage: dict[int, float], cuts: set[int]) -> float:
    selected = [damage[edge] for edge in cuts]
    internal = [value for edge, value in damage.items() if edge not in cuts]
    if not selected or not internal:
        raise ValueError("margin requires selected and unselected edges")
    return float(statistics.fmean(internal) - statistics.fmean(selected))


def cut_overlap(left: set[int], right: set[int]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("cut sets must be nonempty and matched in size")
    return len(left & right) / len(left)


@torch.no_grad()
def score_document(
    backend: HFHiddenBackend,
    chunk: Any,
    args: argparse.Namespace,
    layer: int,
) -> list[dict[str, Any]]:
    ids, _ = encode_with_offsets(backend, chunk.text)
    ids = ids[: int(args.max_tokens)]
    token_count = int(ids.numel())
    edges = [
        edge
        for edge in range(token_count - 1)
        if edge + 1 >= max(int(args.min_tokens), int(args.local_tokens))
        and token_count - (edge + 1) >= int(args.window)
    ]
    full_hidden = backend.hidden_for_ids(ids, layer=layer)
    full_logits = backend.model(
        input_ids=ids.to(backend.device).unsqueeze(0), use_cache=False
    ).logits[0].detach().cpu().float()
    by_condition: dict[str, tuple[dict[int, float], dict[int, float]]] = {}
    for condition in CONDITIONS:
        values = condition_scores_and_damage(
            backend,
            ids,
            full_hidden,
            full_logits,
            edges,
            condition=condition,
            layer=layer,
            window=int(args.window),
            skip=int(args.skip),
            batch_size=int(args.batch_size),
            local_tokens=int(args.local_tokens),
        )
        if values is not None:
            by_condition[condition] = values
    if "empty" not in by_condition:
        raise AssertionError("empty reset condition is required")

    atom_count = atom_count_for(
        token_count,
        int(args.target_tokens),
        int(args.min_tokens),
        int(args.max_atom_tokens),
    )
    cuts: dict[str, set[int]] = {}
    for condition, (scores, _) in by_condition.items():
        spans = method_segments(
            method="right_reset",
            token_count=token_count,
            scores=scores,
            atom_count=atom_count,
            min_tokens=int(args.min_tokens),
            max_tokens=int(args.max_atom_tokens),
            target_tokens=int(args.target_tokens),
            length_penalty=float(args.length_penalty),
        )
        cuts[condition] = {end - 1 for _, end in spans[:-1]}
    empty_damage = by_condition["empty"][1]
    empty_cuts = cuts["empty"]
    rows = []
    for condition, (_, condition_damage) in by_condition.items():
        rows.append(
            {
                "source": chunk.source,
                "kind": chunk.kind,
                "doc_id": chunk.doc_id,
                "condition": condition,
                "tokens": token_count,
                "candidate_edges": len(edges),
                "matched_margin": margin(condition_damage, cuts[condition]),
                "condition_cuts_on_empty_target": margin(empty_damage, cuts[condition]),
                "empty_cuts_on_condition_target": margin(condition_damage, empty_cuts),
                "cut_overlap_with_empty": cut_overlap(cuts[condition], empty_cuts),
                "selected_edges": json.dumps(sorted(cuts[condition])),
            }
        )
    return rows


def summarize(
    rows: Sequence[dict[str, Any]], *, bootstrap_samples: int, seed: int
) -> list[dict[str, Any]]:
    source_by_doc = {str(row["doc_id"]): str(row["source"]) for row in rows}
    output = []
    for index, condition in enumerate(CONDITIONS):
        local = [row for row in rows if row["condition"] == condition]
        if not local:
            continue
        by_doc = {
            str(row["doc_id"]): float(row["condition_cuts_on_empty_target"])
            for row in local
        }
        low, high = cluster_bootstrap(
            by_doc,
            source_by_doc,
            samples=int(bootstrap_samples),
            seed=int(seed) + index,
        )
        reverse_by_doc = {
            str(row["doc_id"]): float(row["empty_cuts_on_condition_target"])
            for row in local
        }
        reverse_low, reverse_high = cluster_bootstrap(
            reverse_by_doc,
            source_by_doc,
            samples=int(bootstrap_samples),
            seed=int(seed) + 100 + index,
        )
        output.append(
            {
                "condition": condition,
                "documents": len(local),
                "matched_margin": statistics.fmean(float(row["matched_margin"]) for row in local),
                "condition_cuts_on_empty_target": statistics.fmean(by_doc.values()),
                "condition_cuts_on_empty_target_ci95": [low, high],
                "empty_cuts_on_condition_target": statistics.fmean(
                    reverse_by_doc.values()
                ),
                "empty_cuts_on_condition_target_ci95": [reverse_low, reverse_high],
                "cut_overlap_with_empty": statistics.fmean(
                    float(row["cut_overlap_with_empty"]) for row in local
                ),
            }
        )
    return output


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Reset-condition controls",
        "",
        f"Model: `{payload['model']}`",
        "",
        "| Condition | Matched margin | Cuts evaluated on empty-reset KL [95% CI] | Empty cuts on condition KL | Cut overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["summary"]:
        lines.append(
            f"| `{row['condition']}` | {row['matched_margin']:.6g} | "
            f"{row['condition_cuts_on_empty_target']:.6g} "
            f"[{row['condition_cuts_on_empty_target_ci95'][0]:.6g}, {row['condition_cuts_on_empty_target_ci95'][1]:.6g}] | "
            f"{row['empty_cuts_on_condition_target']:.6g} "
            f"[{row['empty_cuts_on_condition_target_ci95'][0]:.6g}, {row['empty_cuts_on_condition_target_ci95'][1]:.6g}] | "
            f"{row['cut_overlap_with_empty']:.3f} |"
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
    parser.add_argument("--output-dir", type=Path, default=Path("results/reset_conditions_qwen3"))
    parser.add_argument("--protocol-file", type=Path, default=PROTOCOL)
    parser.add_argument("--max-sources", type=int, default=10)
    parser.add_argument("--chunks-per-source", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--local-tokens", type=int, default=8)
    parser.add_argument("--min-tokens", type=int, default=16)
    parser.add_argument("--target-tokens", type=int, default=32)
    parser.add_argument("--max-atom-tokens", type=int, default=48)
    parser.add_argument("--length-penalty", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--excluded-seed", type=int, default=20260710)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 2 <= int(args.max_sources) <= len(SOURCES):
        raise ValueError("max_sources is out of range")
    if not 1 <= int(args.min_tokens) <= int(args.target_tokens) <= int(args.max_atom_tokens):
        raise ValueError("chunk lengths must satisfy min <= target <= max")
    if not 0 <= int(args.skip) < int(args.window) - 1:
        raise ValueError("skip must leave an output target")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol_file.read_text(encoding="utf-8"))
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    sources = fetch_sources(args.cache_dir, SOURCES[: int(args.max_sources)])
    backend = HFHiddenBackend.load(
        args.model,
        revision=args.model_revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=bool(args.local_files_only),
    )
    layers = model_num_hidden_layers(backend.model)
    layer = max(1, min(layers, round(layers * float(args.layer_depth))))
    chunks = choose_disjoint_chunks(
        backend.tokenizer,
        sources,
        max_tokens=int(args.max_tokens),
        chunks_per_source=int(args.chunks_per_source),
        seed=int(args.seed),
        excluded_seed=int(args.excluded_seed),
    )
    started = time.perf_counter()
    rows = []
    for index, chunk in enumerate(chunks, start=1):
        rows.extend(score_document(backend, chunk, args, layer))
        print(f"[{index}/{len(chunks)}] {chunk.doc_id}", flush=True)
    summary = summarize(
        rows, bootstrap_samples=int(args.bootstrap_samples), seed=int(args.seed)
    )
    payload = {
        "format": "right_reset_conditions.v1",
        "model": args.model,
        "revision": args.model_revision,
        "layer": layer,
        "seconds": time.perf_counter() - started,
        "summary": summary,
    }
    write_csv(args.output_dir / "document_conditions.csv", rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(args.output_dir / "report.md", payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
