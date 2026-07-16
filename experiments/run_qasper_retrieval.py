"""Frozen QASPER evidence-retrieval experiment for Right Reset chunking."""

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
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from experiments.run_causal_atom_benchmark import (
    atom_count_for,
    fixed_k_segments,
    percentile_utilities,
)
from experiments.run_cut_damage import stable_hash, write_csv
from experiments.run_native_atom_benchmark import is_word_boundary
from right_reset_atomizer.hidden import HFHiddenBackend
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


PROTOCOL_PATH = Path("experiments/qasper_retrieval_protocol_v1.json")
CHUNKER_MODEL = "Qwen/Qwen3-4B-Base"
CHUNKER_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
BGE_MODEL = "BAAI/bge-base-en-v1.5"
BGE_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QWEN_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
METHODS = (
    "right_reset",
    "output_nll_invariance",
    "embedding_boundary",
    "paragraph_boundary",
    "sentence_length",
    "fixed_grid",
    "random_seeded",
)
NON_COUNTERFACTUAL = tuple(
    method for method in METHODS if method not in {"right_reset", "output_nll_invariance"}
)
RETRIEVERS = (
    ("bge_base_en_v1_5", BGE_MODEL, BGE_REVISION),
    ("qwen3_embedding_0_6b", QWEN_EMBED_MODEL, QWEN_EMBED_REVISION),
)
METRICS = (
    "evidence_recall_512",
    "evidence_recall_1024",
    "evidence_hit_512",
    "evidence_hit_1024",
    "mrr",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
)


@dataclass(frozen=True)
class Paragraph:
    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    evidence_sets: tuple[frozenset[int], ...]


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    text: str
    paragraphs: tuple[Paragraph, ...]
    block_ends: tuple[int, ...]
    questions: tuple[Question, ...]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_paper(paper_id: str, payload: dict[str, Any]) -> Paper:
    parts: list[str] = []
    paragraphs: list[Paragraph] = []
    block_ends: list[int] = []
    cursor = 0

    def append_block(value: str, *, evidence_paragraph: bool = False) -> None:
        nonlocal cursor
        text = str(value).strip()
        if not text:
            return
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(text)
        cursor += len(text)
        block_ends.append(cursor)
        if evidence_paragraph:
            paragraphs.append(Paragraph(len(paragraphs), start, cursor, text))

    append_block(str(payload["title"]))
    append_block("Abstract")
    append_block(str(payload.get("abstract", "")))
    for section in payload["full_text"]:
        append_block(str(section.get("section_name", "")))
        for paragraph in section.get("paragraphs", []):
            append_block(str(paragraph), evidence_paragraph=True)

    text = "".join(parts)
    paragraph_lookup: dict[str, set[int]] = {}
    for paragraph in paragraphs:
        paragraph_lookup.setdefault(normalize_text(paragraph.text), set()).add(paragraph.index)

    questions: list[Question] = []
    for qa in payload["qas"]:
        evidence_sets: set[frozenset[int]] = set()
        for annotation in qa["answers"]:
            answer = annotation["answer"]
            if bool(answer["unanswerable"]):
                continue
            matched: set[int] = set()
            for evidence in answer.get("evidence", []):
                matched.update(paragraph_lookup.get(normalize_text(evidence), set()))
            if matched:
                evidence_sets.add(frozenset(matched))
        if evidence_sets:
            questions.append(
                Question(
                    question_id=str(qa["question_id"]),
                    text=str(qa["question"]),
                    evidence_sets=tuple(sorted(evidence_sets, key=lambda values: (len(values), sorted(values)))),
                )
            )
    return Paper(
        paper_id=str(paper_id),
        title=str(payload["title"]),
        text=text,
        paragraphs=tuple(paragraphs),
        block_ends=tuple(block_ends),
        questions=tuple(questions),
    )


def load_split(path: Path) -> list[Paper]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [prepare_paper(paper_id, value) for paper_id, value in payload.items()]


def encode_offsets(tokenizer: Any, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(offsets) != int(ids.numel()) or any(end < start for start, end in offsets):
        raise ValueError("invalid tokenizer offsets")
    return ids, offsets


def select_papers(
    papers: Sequence[Paper],
    tokenizer: Any,
    *,
    count: int,
    seed: int,
    split: str,
) -> list[Paper]:
    eligible = []
    for paper in papers:
        if len(paper.questions) < 2:
            continue
        tokens = len(tokenizer(paper.text, add_special_tokens=False)["input_ids"])
        if 2500 <= tokens <= 6000:
            key = stable_hash(f"qasper_retrieval_v1:{split}:{seed}:{paper.paper_id}")
            eligible.append((key, paper.paper_id, paper))
    eligible.sort(key=lambda row: (row[0], row[1]))
    if len(eligible) < count:
        raise ValueError(f"only {len(eligible)} eligible {split} papers for requested count {count}")
    return [paper for _, _, paper in eligible[:count]]


def nearest_edge(offsets: Sequence[tuple[int, int]], position: int) -> int | None:
    if len(offsets) < 2:
        return None
    best: tuple[int, int] | None = None
    for edge in range(len(offsets) - 1):
        boundary = int(offsets[edge + 1][0])
        candidate = (abs(boundary - int(position)), edge)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else int(best[1])


def candidate_edges(
    text: str,
    offsets: Sequence[tuple[int, int]],
    block_ends: Sequence[int],
    *,
    window: int,
    grid: int,
) -> tuple[list[int], set[int], set[int], set[int]]:
    token_count = len(offsets)
    maximum = token_count - int(window) - 1
    if maximum < 0:
        return [], set(), set(), set()
    sentence_positions = {
        int(match.end())
        for match in re.finditer(r"[.!?][\"')\]}]*?(?=\s|$)", text)
    }
    sentence_edges = {
        edge
        for position in sentence_positions
        if (edge := nearest_edge(offsets, position)) is not None
    }
    paragraph_edges = {
        edge
        for position in block_ends
        if (edge := nearest_edge(offsets, position)) is not None
    }
    grid_edges: set[int] = set()
    for anchor in range(int(grid), token_count, int(grid)):
        candidates = [
            edge
            for edge in range(max(0, anchor - 16), min(token_count - 1, anchor + 17))
            if is_word_boundary(text, offsets, edge)
        ]
        if candidates:
            grid_edges.add(min(candidates, key=lambda edge: (abs((edge + 1) - anchor), edge)))
    valid = sorted(
        edge
        for edge in sentence_edges | paragraph_edges | grid_edges
        if 0 <= edge <= maximum and is_word_boundary(text, offsets, edge)
    )
    valid_set = set(valid)
    return valid, sentence_edges & valid_set, paragraph_edges & valid_set, grid_edges & valid_set


@torch.no_grad()
def full_observables(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    *,
    layer: int,
    lm_head_batch: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    model_ids = ids.to(backend.device).unsqueeze(0)
    output = backend.hidden_model(
        input_ids=model_ids,
        output_hidden_states=True,
        use_cache=False,
    )
    states = tuple(output.hidden_states)
    full_hidden = states[int(layer)][0].detach().cpu().float()
    final_hidden = output.last_hidden_state[0]
    lm_head = backend.model.get_output_embeddings()
    losses = []
    for start in range(0, int(ids.numel()) - 1, int(lm_head_batch)):
        end = min(int(ids.numel()) - 1, start + int(lm_head_batch))
        logits = lm_head(final_hidden[start:end]).float()
        targets = ids[start + 1 : end + 1].to(backend.device)
        losses.append(F.cross_entropy(logits, targets, reduction="none").detach().cpu())
        del logits
    full_nll = torch.cat(losses).float()
    del output, states, final_hidden, model_ids
    return full_hidden, full_nll


@torch.no_grad()
def reset_nll_damage(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    edges: Sequence[int],
    full_nll: torch.Tensor,
    *,
    window: int,
    skip: int,
    batch_size: int,
) -> dict[int, float]:
    output: dict[int, float] = {}
    for batch_start in range(0, len(edges), int(batch_size)):
        batch_edges = list(edges[batch_start : batch_start + int(batch_size)])
        reset_ids = torch.stack([ids[edge + 1 : edge + 1 + window] for edge in batch_edges]).to(backend.device)
        positions = torch.stack(
            [torch.arange(edge + 1, edge + 1 + window) for edge in batch_edges]
        ).to(backend.device)
        logits = backend.model(input_ids=reset_ids, position_ids=positions, use_cache=False).logits
        targets = reset_ids[:, skip + 1 : window]
        losses = F.cross_entropy(
            logits[:, skip : window - 1].float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).reshape(len(batch_edges), -1).detach().cpu()
        for row, edge in enumerate(batch_edges):
            start = edge + 1
            reference = full_nll[start + skip : start + window - 1]
            output[int(edge)] = float((losses[row] - reference).mean().item())
        del logits, reset_ids, positions, targets, losses
    return output


def load_embedder(name: str, revision: str, device: str) -> SentenceTransformer:
    kwargs: dict[str, Any] = {"revision": revision, "device": device}
    if name == QWEN_EMBED_MODEL:
        kwargs["tokenizer_kwargs"] = {"padding_side": "left"}
    model = SentenceTransformer(name, **kwargs)
    model.max_seq_length = min(int(model.max_seq_length), 512)
    return model


def embed_texts(
    model: SentenceTransformer,
    texts: Sequence[str],
    *,
    query: bool,
    model_name: str,
    batch_size: int,
) -> np.ndarray:
    values = list(texts)
    kwargs: dict[str, Any] = {}
    if query and model_name == BGE_MODEL:
        values = ["Represent this sentence for searching relevant passages: " + value for value in values]
    elif query and model_name == QWEN_EMBED_MODEL:
        kwargs["prompt_name"] = "query"
    encoded = model.encode(
        values,
        batch_size=int(batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        **kwargs,
    )
    return np.asarray(encoded, dtype=np.float32)


def embedding_boundary_scores(
    model: SentenceTransformer,
    ids: torch.Tensor,
    offsets: Sequence[tuple[int, int]],
    text: str,
    edges: Sequence[int],
    *,
    window: int,
    batch_size: int,
) -> dict[int, float]:
    pairs: list[tuple[str, str]] = []
    for edge in edges:
        left_start = max(0, edge + 1 - int(window))
        right_end = min(int(ids.numel()), edge + 1 + int(window))
        left = text[offsets[left_start][0] : offsets[edge][1]]
        right = text[offsets[edge + 1][0] : offsets[right_end - 1][1]]
        pairs.append((left, right))
    flat = [value for pair in pairs for value in pair]
    embeddings = embed_texts(
        model,
        flat,
        query=False,
        model_name=BGE_MODEL,
        batch_size=batch_size,
    )
    return {
        int(edge): float(1.0 - np.dot(embeddings[2 * index], embeddings[2 * index + 1]))
        for index, edge in enumerate(edges)
    }


def segment_from_scores(
    scores: dict[int, float],
    *,
    token_count: int,
    atom_count: int,
    target: int,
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
        target_tokens=target,
        length_penalty=length_penalty,
    )


def score_and_segment_paper(
    paper: Paper,
    backend: HFHiddenBackend,
    boundary_embedder: SentenceTransformer,
    *,
    layer: int,
    window: int,
    skip: int,
    target: int,
    minimum: int,
    maximum: int,
    length_penalty: float,
    seed: int,
) -> dict[str, Any]:
    ids, offsets = encode_offsets(backend.tokenizer, paper.text)
    edges, sentence_edges, paragraph_edges, grid_edges = candidate_edges(
        paper.text,
        offsets,
        paper.block_ends,
        window=window,
        grid=64,
    )
    if not edges:
        raise ValueError(f"{paper.paper_id} has no candidate edges")
    atom_count = atom_count_for(int(ids.numel()), target, minimum, maximum)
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
            reset_batch_size=16,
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
        batch_size=8,
    )
    embedding_scores = embedding_boundary_scores(
        boundary_embedder,
        ids,
        offsets,
        paper.text,
        edges,
        window=64,
        batch_size=32,
    )
    rng = random.Random(stable_hash(f"qasper:{seed}:{paper.paper_id}"))
    score_sets = {
        "right_reset": rr_scores,
        "output_nll_invariance": {edge: -nll_damage[edge] for edge in edges},
        "embedding_boundary": embedding_scores,
        "paragraph_boundary": {edge: float(edge in paragraph_edges) for edge in edges},
        "sentence_length": {edge: float(edge in sentence_edges) for edge in edges},
        "fixed_grid": {edge: float(edge in grid_edges) for edge in edges},
        "random_seeded": {edge: rng.random() for edge in edges},
    }
    methods: dict[str, Any] = {}
    for method in METHODS:
        spans = segment_from_scores(
            score_sets[method],
            token_count=int(ids.numel()),
            atom_count=atom_count,
            target=target,
            minimum=minimum,
            maximum=maximum,
            length_penalty=length_penalty,
        )
        methods[method] = {
            "spans": [[int(start), int(end)] for start, end in spans],
            "selected_edges": [int(end - 1) for _, end in spans[:-1]],
        }
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "tokens": int(ids.numel()),
        "questions": len(paper.questions),
        "candidate_edges": len(edges),
        "sentence_edges": len(sentence_edges),
        "paragraph_edges": len(paragraph_edges),
        "grid_edges": len(grid_edges),
        "atom_count": atom_count,
        "methods": methods,
    }


def token_spans_to_chunks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    chunks = []
    for index, (start, end) in enumerate(spans):
        char_start = int(offsets[int(start)][0])
        char_end = int(offsets[int(end) - 1][1])
        chunks.append(
            {
                "index": index,
                "token_start": int(start),
                "token_end": int(end),
                "tokens": int(end) - int(start),
                "char_start": char_start,
                "char_end": char_end,
                "text": text[char_start:char_end],
            }
        )
    return chunks


def paragraph_chunk_map(paragraphs: Sequence[Paragraph], chunks: Sequence[dict[str, Any]]) -> dict[int, int]:
    output = {}
    for paragraph in paragraphs:
        overlaps = [
            max(0, min(paragraph.end, int(chunk["char_end"])) - max(paragraph.start, int(chunk["char_start"])))
            for chunk in chunks
        ]
        output[paragraph.index] = int(max(range(len(chunks)), key=lambda index: (overlaps[index], -index)))
    return output


def ranked_budget(rank: Sequence[int], lengths: Sequence[int], budget: int) -> set[int]:
    selected: set[int] = set()
    used = 0
    for index in rank:
        length = int(lengths[int(index)])
        if used + length > int(budget):
            break
        selected.add(int(index))
        used += length
    return selected


def retrieval_metrics(
    rank: Sequence[int],
    lengths: Sequence[int],
    evidence_sets: Sequence[frozenset[int]],
    paragraph_to_chunk: dict[int, int],
) -> dict[str, float]:
    ranked = [int(value) for value in rank]
    relevant = {paragraph_to_chunk[index] for values in evidence_sets for index in values}
    first = min((ranked.index(index) + 1 for index in relevant), default=len(ranked) + 1)
    output = {
        "mrr": 0.0 if first > len(ranked) else 1.0 / first,
        "hit_at_1": float(any(index in relevant for index in ranked[:1])),
        "hit_at_3": float(any(index in relevant for index in ranked[:3])),
        "hit_at_5": float(any(index in relevant for index in ranked[:5])),
    }
    for budget in (512, 1024):
        selected = ranked_budget(ranked, lengths, budget)
        recalls = [
            statistics.fmean(float(paragraph_to_chunk[index] in selected) for index in values)
            for values in evidence_sets
        ]
        recall = max(recalls)
        output[f"evidence_recall_{budget}"] = float(recall)
        output[f"evidence_hit_{budget}"] = float(recall > 0.0)
    return output


def evaluate_retriever(
    papers: Sequence[Paper],
    segmentations: dict[str, dict[str, Any]],
    tokenizer: Any,
    embedder: SentenceTransformer,
    *,
    retriever: str,
    model_name: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for paper_index, paper in enumerate(papers, start=1):
        print(f"[retrieve {retriever} {paper_index}/{len(papers)}] {paper.paper_id}", flush=True)
        _, offsets = encode_offsets(tokenizer, paper.text)
        questions = [question.text for question in paper.questions]
        query_embeddings = embed_texts(
            embedder,
            questions,
            query=True,
            model_name=model_name,
            batch_size=batch_size,
        )
        local = segmentations[paper.paper_id]
        for method in METHODS:
            chunks = token_spans_to_chunks(paper.text, offsets, local["methods"][method]["spans"])
            chunk_embeddings = embed_texts(
                embedder,
                [chunk["text"] for chunk in chunks],
                query=False,
                model_name=model_name,
                batch_size=batch_size,
            )
            similarities = query_embeddings @ chunk_embeddings.T
            mapping = paragraph_chunk_map(paper.paragraphs, chunks)
            lengths = [int(chunk["tokens"]) for chunk in chunks]
            for question_index, question in enumerate(paper.questions):
                rank = np.argsort(-similarities[question_index], kind="stable").tolist()
                metrics = retrieval_metrics(rank, lengths, question.evidence_sets, mapping)
                rows.append(
                    {
                        "paper_id": paper.paper_id,
                        "question_id": question.question_id,
                        "retriever": retriever,
                        "method": method,
                        **metrics,
                    }
                )
    return rows


def bootstrap_summary(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    papers = sorted({str(row["paper_id"]) for row in rows})
    rng = np.random.default_rng(seed)
    summary: list[dict[str, Any]] = []
    pairwise: list[dict[str, Any]] = []
    assessments: dict[str, Any] = {}

    def mean_for(local: Sequence[dict[str, Any]], metric: str) -> float:
        return statistics.fmean(float(row[metric]) for row in local)

    for retriever_index, retriever in enumerate(sorted({str(row["retriever"]) for row in rows})):
        local_retriever = [row for row in rows if row["retriever"] == retriever]
        by_paper = {
            paper: [row for row in local_retriever if row["paper_id"] == paper]
            for paper in papers
        }
        replicate_papers = [
            rng.choice(papers, size=len(papers), replace=True).tolist()
            for _ in range(int(samples))
        ]
        for method in METHODS:
            local_method = [row for row in local_retriever if row["method"] == method]
            for metric in METRICS:
                replicates = []
                for sampled in replicate_papers:
                    values = [
                        row
                        for paper in sampled
                        for row in by_paper[str(paper)]
                        if row["method"] == method
                    ]
                    replicates.append(mean_for(values, metric))
                summary.append(
                    {
                        "retriever": retriever,
                        "method": method,
                        "metric": metric,
                        "mean": mean_for(local_method, metric),
                        "ci_low": float(np.quantile(replicates, 0.025)),
                        "ci_high": float(np.quantile(replicates, 0.975)),
                        "questions": len(local_method),
                        "papers": len(papers),
                    }
                )
        for comparator in METHODS:
            if comparator == "right_reset":
                continue
            for metric in METRICS:
                differences = []
                for sampled in replicate_papers:
                    rr_values = [
                        row for paper in sampled for row in by_paper[str(paper)] if row["method"] == "right_reset"
                    ]
                    other_values = [
                        row for paper in sampled for row in by_paper[str(paper)] if row["method"] == comparator
                    ]
                    differences.append(mean_for(rr_values, metric) - mean_for(other_values, metric))
                rr_point = mean_for([row for row in local_retriever if row["method"] == "right_reset"], metric)
                other_point = mean_for([row for row in local_retriever if row["method"] == comparator], metric)
                pairwise.append(
                    {
                        "retriever": retriever,
                        "metric": metric,
                        "comparator": comparator,
                        "rr_minus_comparator": rr_point - other_point,
                        "ci_low": float(np.quantile(differences, 0.025)),
                        "ci_high": float(np.quantile(differences, 0.975)),
                    }
                )

        primary = "evidence_recall_1024"
        rr_point = mean_for([row for row in local_retriever if row["method"] == "right_reset"], primary)
        comparator_points = {
            method: mean_for([row for row in local_retriever if row["method"] == method], primary)
            for method in METHODS
            if method != "right_reset"
        }
        adjusted = []
        framework = []
        for sampled in replicate_papers:
            method_means = {
                method: mean_for(
                    [row for paper in sampled for row in by_paper[str(paper)] if row["method"] == method],
                    primary,
                )
                for method in METHODS
            }
            adjusted.append(method_means["right_reset"] - max(value for method, value in method_means.items() if method != "right_reset"))
            framework.append(
                max(method_means["right_reset"], method_means["output_nll_invariance"])
                - max(method_means[method] for method in NON_COUNTERFACTUAL)
            )
        assessments[retriever] = {
            "primary_metric": primary,
            "right_reset": rr_point,
            "strongest_comparator": max(comparator_points, key=comparator_points.get),
            "strongest_comparator_mean": max(comparator_points.values()),
            "selection_adjusted_delta": rr_point - max(comparator_points.values()),
            "selection_adjusted_ci_low": float(np.quantile(adjusted, 0.025)),
            "selection_adjusted_ci_high": float(np.quantile(adjusted, 0.975)),
            "strong_rr_outcome": bool(
                rr_point > max(comparator_points.values()) and float(np.quantile(adjusted, 0.025)) > 0.0
            ),
            "framework_delta_ci_low": float(np.quantile(framework, 0.025)),
            "framework_delta_ci_high": float(np.quantile(framework, 0.975)),
            "framework_positive": bool(float(np.quantile(framework, 0.025)) > 0.0),
        }
    return summary, pairwise, assessments


def write_report(
    path: Path,
    summary: Sequence[dict[str, Any]],
    assessments: dict[str, Any],
    segmentations: dict[str, dict[str, Any]],
) -> None:
    lines = [
        "# QASPER retrieval experiment",
        "",
        "This report is generated from the frozen v1 protocol. No manuscript files are modified by the experiment.",
        "",
        f"- Papers: `{len(segmentations)}`",
        f"- Questions: `{next(iter(summary))['questions'] if summary else 0}`",
        f"- Methods: `{len(METHODS)}`",
        "",
        "## Primary evidence recall at a 1024-token budget",
        "",
    ]
    for retriever in sorted(assessments):
        assessment = assessments[retriever]
        lines.extend(
            [
                f"### `{retriever}`",
                "",
                "| Method | Mean [95% CI] |",
                "|---|---:|",
            ]
        )
        local = [
            row
            for row in summary
            if row["retriever"] == retriever and row["metric"] == "evidence_recall_1024"
        ]
        for row in sorted(local, key=lambda value: float(value["mean"]), reverse=True):
            lines.append(
                f"| `{row['method']}` | {float(row['mean']):.4f} "
                f"[{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}] |"
            )
        lines.extend(
            [
                "",
                f"- Strongest RR comparator: `{assessment['strongest_comparator']}`",
                f"- Selection-adjusted RR delta: `{assessment['selection_adjusted_delta']:.4f}` "
                f"[{assessment['selection_adjusted_ci_low']:.4f}, {assessment['selection_adjusted_ci_high']:.4f}]",
                f"- Frozen strong-RR criterion met: `{assessment['strong_rr_outcome']}`",
                f"- Framework-vs-non-counterfactual interval: "
                f"`[{assessment['framework_delta_ci_low']:.4f}, {assessment['framework_delta_ci_high']:.4f}]`",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "evaluation"), default="evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path("data/qasper_v03"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/qasper_retrieval_v1"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def resolved_device(value: str) -> str:
    if value != "auto":
        return value
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    split = "train" if args.phase == "pilot" else "dev"
    count = 3 if args.phase == "pilot" else 50
    data_path = args.data_dir / f"qasper-{split}-v0.3.json"
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    segments_path = args.output_dir / "segmentations.json"
    if (args.output_dir / "summary.json").exists() and not args.resume:
        raise FileExistsError("completed output exists; pass --resume to reuse it")

    backend = HFHiddenBackend.load(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    papers = select_papers(
        load_split(data_path),
        backend.tokenizer,
        count=count,
        seed=args.seed,
        split=split,
    )
    preregistration = {
        **protocol,
        "runtime": {
            "phase": args.phase,
            "data_file": str(data_path),
            "data_sha256": sha256_file(data_path),
            "selected_paper_ids": [paper.paper_id for paper in papers],
            "device": resolved_device(args.device),
            "dtype": args.dtype,
            "seed": args.seed,
            "bootstrap_samples": args.bootstrap_samples,
        },
    }
    prereg_path = args.output_dir / "preregistration.json"
    if prereg_path.exists():
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))
        if existing != preregistration:
            raise ValueError("existing preregistration differs from requested run")
    else:
        prereg_path.write_text(json.dumps(preregistration, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    device = resolved_device(args.device)
    boundary_embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
    segmentations = json.loads(segments_path.read_text(encoding="utf-8")) if segments_path.exists() else {}
    start_time = time.perf_counter()
    for index, paper in enumerate(papers, start=1):
        if paper.paper_id in segmentations:
            print(f"[segment {index}/{len(papers)}] {paper.paper_id} cached", flush=True)
            continue
        print(f"[segment {index}/{len(papers)}] {paper.paper_id}", flush=True)
        segmentations[paper.paper_id] = score_and_segment_paper(
            paper,
            backend,
            boundary_embedder,
            layer=27,
            window=24,
            skip=1,
            target=256,
            minimum=128,
            maximum=384,
            length_penalty=0.1,
            seed=args.seed,
        )
        segments_path.write_text(json.dumps(segmentations, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    del backend, boundary_embedder
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    all_rows = []
    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        local_files_only=True,
    )
    for retriever, model_name, revision in RETRIEVERS:
        embedder = load_embedder(model_name, revision, device)
        all_rows.extend(
            evaluate_retriever(
                papers,
                segmentations,
                tokenizer,
                embedder,
                retriever=retriever,
                model_name=model_name,
                batch_size=16 if model_name == QWEN_EMBED_MODEL else 32,
            )
        )
        del embedder
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    summary, pairwise, assessments = bootstrap_summary(
        all_rows,
        samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    write_csv(args.output_dir / "retrieval_rows.csv", all_rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    write_csv(args.output_dir / "pairwise_comparisons.csv", pairwise)
    payload = {
        "phase": args.phase,
        "papers": len(papers),
        "questions": sum(len(paper.questions) for paper in papers),
        "methods": list(METHODS),
        "retrievers": [value[0] for value in RETRIEVERS],
        "assessments": assessments,
        "seconds": time.perf_counter() - start_time,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "report.md", summary, assessments, segmentations)
    print(json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
