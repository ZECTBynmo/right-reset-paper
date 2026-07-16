"""Unknown-count, multi-domain hidden-record segmentation benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from experiments.run_causal_atom_benchmark import percentile_utilities
from experiments.run_cut_damage import stable_hash, write_csv
from experiments.run_hidden_record_boundary import (
    average_precision,
    normalize_record_text,
    overlap_size,
    passive_surprisal_scores,
    stream_candidate_edges,
    token_chunks,
)
from experiments.run_qasper_retrieval import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embedding_boundary_scores,
    embed_texts,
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


PROTOCOL_PATH = Path("experiments/open_record_benchmark_protocol_v2.json")
DOMAINS = ("scifact", "nfcorpus", "fiqa")
METHODS = (
    "right_reset",
    "observed_token_lr",
    "embedding_boundary",
    "passive_surprisal",
    "sentence_192",
    "fixed_192",
    "random_seeded",
    "oracle_records",
)
SCORED_METHODS = METHODS[:-1]
ADAPTIVE_METHODS = (
    "right_reset",
    "observed_token_lr",
    "embedding_boundary",
    "passive_surprisal",
    "random_seeded",
)
COUNTERFACTUAL = ("right_reset", "observed_token_lr")
CONVENTIONAL = (
    "embedding_boundary",
    "passive_surprisal",
    "sentence_192",
    "fixed_192",
)
BOUNDARY_METRICS = (
    "exact_f1",
    "tolerant_f1_8",
    "count_abs_error",
    "record_reconstruction_f1",
)
RETRIEVAL_METRICS = ("token_recall_384", "token_precision_384", "token_f1_384", "hit_384")
PENALTY_GRID = tuple(index / 40.0 for index in range(41))


@dataclass(frozen=True)
class Record:
    domain: str
    record_id: str
    text: str
    tokens: int
    query_id: str
    query_text: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class StreamQuery:
    query_id: str
    text: str
    relevant_indices: tuple[int, ...]


@dataclass(frozen=True)
class Stream:
    domain: str
    stream_id: str
    records: tuple[Record, ...]
    text: str
    record_char_spans: tuple[tuple[int, int], ...]
    queries: tuple[StreamQuery, ...]
    adjacent_similarities: tuple[float, ...]


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_domain_records(
    root: Path,
    domain: str,
    split: str,
    tokenizer: Any,
    *,
    excluded_ids: set[str] | None = None,
) -> list[Record]:
    path = root / domain
    corpus = {str(row["_id"]): row for row in load_jsonl(path / "corpus.jsonl")}
    queries = {str(row["_id"]): str(row["text"]) for row in load_jsonl(path / "queries.jsonl")}
    relevant: dict[str, set[str]] = defaultdict(set)
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant[str(row["query-id"])].add(str(row["corpus-id"]))
    doc_queries: dict[str, list[str]] = defaultdict(list)
    for query_id, record_ids in relevant.items():
        for record_id in record_ids:
            doc_queries[record_id].append(query_id)
    excluded = excluded_ids or set()
    output: list[Record] = []
    for record_id, query_ids in doc_queries.items():
        if record_id in excluded or record_id not in corpus:
            continue
        text = normalize_record_text(corpus[record_id].get("text", ""))
        if not text:
            continue
        tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if not 64 <= tokens <= 256:
            continue
        query_id = min(
            query_ids,
            key=lambda value: (
                len(relevant[value]),
                stable_hash(f"open-record-query:{domain}:{split}:{record_id}:{value}"),
            ),
        )
        output.append(
            Record(
                domain=domain,
                record_id=record_id,
                text=text,
                tokens=tokens,
                query_id=query_id,
                query_text=queries[query_id],
                relevant_ids=frozenset(relevant[query_id]),
            )
        )
    return output


def build_stream(
    domain: str,
    stream_id: str,
    records: Sequence[Record],
    adjacent_similarities: Sequence[float],
) -> Stream:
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
    queries: list[StreamQuery] = []
    seen: set[str] = set()
    for record in records:
        if record.query_id in seen:
            continue
        seen.add(record.query_id)
        relevant_indices = tuple(
            index for index, candidate in enumerate(records) if candidate.record_id in record.relevant_ids
        )
        queries.append(StreamQuery(record.query_id, record.query_text, relevant_indices))
    return Stream(
        domain=domain,
        stream_id=stream_id,
        records=tuple(records),
        text="".join(parts),
        record_char_spans=tuple(spans),
        queries=tuple(queries),
        adjacent_similarities=tuple(float(value) for value in adjacent_similarities),
    )


def group_records(
    records: Sequence[Record],
    embeddings: np.ndarray,
    *,
    domain: str,
    phase: str,
    stream_count: int,
    seed: int,
) -> list[Stream]:
    values = np.asarray(embeddings, dtype=np.float32)
    order = sorted(
        range(len(records)),
        key=lambda index: (
            stable_hash(f"open-record-seed:{domain}:{phase}:{seed}:{records[index].record_id}"),
            records[index].record_id,
        ),
    )
    unused = set(range(len(records)))
    streams: list[Stream] = []
    for stream_index in range(stream_count):
        stream_id = f"{phase}_{domain}_{stream_index:03d}"
        count = 3 + stable_hash(f"open-record-count:{seed}:{stream_id}") % 4
        first = next(index for index in order if index in unused)
        chosen = [first]
        unused.remove(first)
        similarities: list[float] = []
        while len(chosen) < count:
            previous = chosen[-1]
            candidate = max(
                unused,
                key=lambda index: (
                    float(np.dot(values[previous], values[index])),
                    -stable_hash(f"open-record-neighbor:{seed}:{records[index].record_id}"),
                ),
            )
            similarities.append(float(np.dot(values[previous], values[candidate])))
            chosen.append(candidate)
            unused.remove(candidate)
        streams.append(
            build_stream(domain, stream_id, [records[index] for index in chosen], similarities)
        )
    return streams


def serialize_stream(stream: Stream) -> dict[str, Any]:
    return {
        "domain": stream.domain,
        "stream_id": stream.stream_id,
        "text": stream.text,
        "record_ids": [record.record_id for record in stream.records],
        "record_char_spans": [list(span) for span in stream.record_char_spans],
        "record_token_lengths": [record.tokens for record in stream.records],
        "queries": [
            {"query_id": query.query_id, "text": query.text, "relevant_indices": list(query.relevant_indices)}
            for query in stream.queries
        ],
        "adjacent_similarities": list(stream.adjacent_similarities),
    }


def gold_partition(
    offsets: Sequence[tuple[int, int]], record_char_spans: Sequence[tuple[int, int]]
) -> tuple[list[tuple[int, int]], list[int]]:
    edges = []
    for char_start, _ in record_char_spans[1:]:
        edge = nearest_edge(offsets, int(char_start))
        if edge is None:
            raise ValueError("could not map record join to a token edge")
        edges.append(int(edge))
    token_count = len(offsets)
    ends = [edge + 1 for edge in edges] + [token_count]
    starts = [0] + ends[:-1]
    return list(zip(starts, ends)), edges


def open_segments(
    scores: dict[int, float],
    *,
    token_count: int,
    cut_penalty: float,
    minimum: int = 48,
    maximum: int = 384,
    target: int = 192,
    length_penalty: float = 0.02,
) -> list[tuple[int, int]]:
    utilities = percentile_utilities(scores, sorted(scores))
    negative = float("-inf")
    endpoints = sorted({edge + 1 for edge in utilities} | {token_count})
    dp: dict[int, float] = {0: 0.0}
    previous: dict[int, int] = {}
    for end in endpoints:
        best = negative
        best_start: int | None = None
        boundary_gain = 0.0 if end == token_count else utilities[end - 1] - float(cut_penalty)
        for start, prior in list(dp.items()):
            length = end - start
            if length < minimum or length > maximum:
                continue
            cost = float(length_penalty) * ((end - start - target) / target) ** 2
            value = prior + boundary_gain - cost
            if value > best:
                best = value
                best_start = start
        if best_start is not None:
            dp[end] = best
            previous[end] = best_start
    if token_count not in dp or not math.isfinite(dp[token_count]):
        raise ValueError("no feasible open-count segmentation")
    spans = []
    end = token_count
    while end:
        start = previous.get(end)
        if start is None:
            raise RuntimeError("incomplete open-count backtrace")
        spans.append((start, end))
        end = start
    spans.reverse()
    return spans


def matched_count(selected: Sequence[int], gold: Sequence[int], tolerance: int) -> int:
    left = sorted(int(value) for value in selected)
    right = sorted(int(value) for value in gold)
    i = j = matches = 0
    while i < len(left) and j < len(right):
        if abs(left[i] - right[j]) <= tolerance:
            matches += 1
            i += 1
            j += 1
        elif left[i] < right[j] - tolerance:
            i += 1
        else:
            j += 1
    return matches


def boundary_f1(selected: Sequence[int], gold: Sequence[int], tolerance: int = 0) -> float:
    matches = matched_count(selected, gold, tolerance)
    precision = matches / len(selected) if selected else 0.0
    recall = matches / len(gold) if gold else 1.0
    return 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)


def reconstruction_f1(predicted: Sequence[Sequence[int]], gold: Sequence[Sequence[int]]) -> float:
    values = []
    for gold_span in gold:
        gold_length = int(gold_span[1]) - int(gold_span[0])
        best = 0.0
        for predicted_span in predicted:
            overlap = overlap_size(gold_span, predicted_span)
            predicted_length = int(predicted_span[1]) - int(predicted_span[0])
            if overlap:
                precision = overlap / predicted_length
                recall = overlap / gold_length
                best = max(best, 2.0 * precision * recall / (precision + recall))
        values.append(best)
    return statistics.fmean(values)


def fixed_grid_scores(edges: Sequence[int], *, target: int = 192) -> dict[int, float]:
    output = {}
    for edge in edges:
        remainder = (int(edge) + 1) % target
        output[int(edge)] = -float(min(remainder, target - remainder))
    return output


def fixed_segments(token_count: int, *, target: int = 192, minimum: int = 48) -> list[tuple[int, int]]:
    ends = list(range(target, token_count, target))
    if ends and token_count - ends[-1] < minimum:
        ends.pop()
    endpoints = ends + [token_count]
    starts = [0] + endpoints[:-1]
    return list(zip(starts, endpoints))


def sentence_segments(
    token_count: int,
    sentence_edges: Sequence[int],
    fallback_edges: Sequence[int],
    *,
    target: int = 192,
    minimum: int = 48,
    maximum: int = 384,
) -> list[tuple[int, int]]:
    sentence_ends = sorted({int(edge) + 1 for edge in sentence_edges})
    fallback_ends = sorted({int(edge) + 1 for edge in fallback_edges})
    spans = []
    start = 0
    while token_count - start > target + minimum:
        valid = [end for end in sentence_ends if minimum <= end - start <= maximum]
        if not valid:
            valid = [end for end in fallback_ends if minimum <= end - start <= maximum]
        if not valid:
            raise ValueError("sentence chunker has no feasible next edge")
        end = min(valid, key=lambda value: (abs((value - start) - target), value))
        spans.append((start, end))
        start = end
    spans.append((start, token_count))
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < minimum:
        spans[-2:] = [(spans[-2][0], token_count)]
    return spans


@torch.no_grad()
def score_stream(
    stream: Stream,
    backend: HFHiddenBackend,
    precomputed_embedding_scores: dict[int, float],
    *,
    seed: int,
) -> dict[str, Any]:
    ids, offsets = encode_offsets(backend.tokenizer, stream.text)
    edges, sentence_edges, grid_edges = stream_candidate_edges(stream.text, offsets, window=24)
    gold_spans, gold_edges = gold_partition(offsets, stream.record_char_spans)
    full_hidden, full_nll = full_observables(backend, ids, layer=27)
    eligible = tuple(edge in set(edges) for edge in range(int(ids.numel()) - 1))
    rr_values = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=27,
            reset_window_tokens=24,
            reset_skip_first=1,
            reset_batch_size=8,
            require_full_window=True,
            position_mode="preserve",
        ),
        eligible_boundaries=eligible,
    ).strength
    nll_damage = reset_nll_damage(
        backend, ids, edges, full_nll, window=24, skip=1, batch_size=4
    )
    rng = random.Random(stable_hash(f"open-record-random:{seed}:{stream.stream_id}"))
    score_sets = {
        "right_reset": {edge: float(rr_values[edge]) for edge in edges if rr_values[edge] is not None},
        "observed_token_lr": {edge: -float(nll_damage[edge]) for edge in edges},
        "embedding_boundary": {edge: float(precomputed_embedding_scores[edge]) for edge in edges},
        "passive_surprisal": passive_surprisal_scores(full_nll, edges),
        "random_seeded": {edge: rng.random() for edge in edges},
    }
    return {
        "domain": stream.domain,
        "stream_id": stream.stream_id,
        "tokens": int(ids.numel()),
        "record_ids": [record.record_id for record in stream.records],
        "gold_spans": [list(span) for span in gold_spans],
        "gold_edges": gold_edges,
        "candidate_edges": len(edges),
        "candidate_gold_recall": statistics.fmean(float(edge in set(edges)) for edge in gold_edges),
        "adjacent_similarities": list(stream.adjacent_similarities),
        "scores": {
            method: {str(edge): float(value) for edge, value in values.items()}
            for method, values in score_sets.items()
        },
        "sentence_edges": sorted(sentence_edges),
        "grid_edges": sorted(grid_edges),
    }


def method_spans(result: dict[str, Any], method: str, penalty: float) -> list[tuple[int, int]]:
    if method == "oracle_records":
        return [tuple(span) for span in result["gold_spans"]]
    if method == "fixed_192":
        return fixed_segments(int(result["tokens"]))
    if method == "sentence_192":
        fallback = [int(edge) for edge in result["scores"]["right_reset"]]
        return sentence_segments(
            int(result["tokens"]), result["sentence_edges"], fallback
        )
    scores = {int(edge): float(value) for edge, value in result["scores"][method].items()}
    return open_segments(scores, token_count=int(result["tokens"]), cut_penalty=penalty)


def result_metrics(result: dict[str, Any], spans: Sequence[Sequence[int]]) -> dict[str, float]:
    selected = [int(end) - 1 for _, end in spans[:-1]]
    gold = [int(value) for value in result["gold_edges"]]
    return {
        "exact_f1": boundary_f1(selected, gold, 0),
        "tolerant_f1_8": boundary_f1(selected, gold, 8),
        "count_abs_error": float(abs(len(spans) - len(result["gold_spans"]))),
        "record_reconstruction_f1": reconstruction_f1(spans, result["gold_spans"]),
        "predicted_chunks": float(len(spans)),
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
                result_metrics(result, method_spans(result, method, penalty))
                for result in results.values()
            ]
            exact_f1 = statistics.fmean(value["exact_f1"] for value in metrics)
            count_error = statistics.fmean(value["count_abs_error"] for value in metrics)
            curves.append(
                {
                    "method": method,
                    "penalty": penalty,
                    "exact_f1": exact_f1,
                    "count_abs_error": count_error,
                }
            )
            candidates.append((exact_f1, penalty))
        penalties[method] = float(max(candidates)[1])
    penalties["sentence_192"] = 0.0
    penalties["fixed_192"] = 0.0
    penalties["oracle_records"] = 0.0
    return penalties, curves


def materialize_boundary_rows(
    results: dict[str, dict[str, Any]], penalties: dict[str, float]
) -> list[dict[str, Any]]:
    rows = []
    for result in results.values():
        result["methods"] = {}
        for method in METHODS:
            spans = method_spans(result, method, float(penalties[method]))
            metrics = result_metrics(result, spans)
            result["methods"][method] = {
                "spans": [list(span) for span in spans],
                "selected_edges": [end - 1 for _, end in spans[:-1]],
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


def bm25_scores(query: str, documents: Sequence[str]) -> np.ndarray:
    tokenize = lambda value: re.findall(r"[a-z0-9]+", value.lower())
    docs = [tokenize(value) for value in documents]
    query_terms = tokenize(query)
    lengths = [len(value) for value in docs]
    average_length = statistics.fmean(lengths) if lengths else 1.0
    document_frequency = Counter(term for terms in docs for term in set(terms))
    scores = []
    for terms, length in zip(docs, lengths):
        frequencies = Counter(terms)
        score = 0.0
        for term in query_terms:
            df = document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = frequencies.get(term, 0)
            denominator = tf + 1.2 * (1.0 - 0.75 + 0.75 * length / average_length)
            score += idf * tf * 2.2 / denominator
        scores.append(score)
    return np.asarray(scores, dtype=np.float32)


def ranked_budget(rank: Sequence[int], spans: Sequence[Sequence[int]], budget: int = 384) -> list[int]:
    selected = []
    used = 0
    for index in rank:
        start, end = spans[int(index)]
        length = int(end) - int(start)
        if used + length <= budget:
            selected.append(int(index))
            used += length
    return selected


def retrieval_metrics(
    selected: Sequence[int],
    spans: Sequence[Sequence[int]],
    gold_spans: Sequence[Sequence[int]],
    relevant_indices: Sequence[int],
) -> dict[str, float]:
    relevant = [gold_spans[int(index)] for index in relevant_indices]
    relevant_tokens = sum(int(end) - int(start) for start, end in relevant)
    selected_tokens = sum(int(spans[index][1]) - int(spans[index][0]) for index in selected)
    overlap = sum(
        overlap_size(spans[index], gold_span)
        for index in selected
        for gold_span in relevant
    )
    recall = overlap / relevant_tokens if relevant_tokens else 0.0
    precision = overlap / selected_tokens if selected_tokens else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    return {
        "token_recall_384": float(recall),
        "token_precision_384": float(precision),
        "token_f1_384": float(f1),
        "hit_384": float(overlap > 0),
    }


def evaluate_retrieval(
    streams: Sequence[Stream],
    results: dict[str, dict[str, Any]],
    tokenizer: Any,
    embedder: SentenceTransformer,
) -> list[dict[str, Any]]:
    rows = []
    for index, stream in enumerate(streams, start=1):
        print(f"[retrieve {index}/{len(streams)}] {stream.stream_id}", flush=True)
        result = results[stream.stream_id]
        _, offsets = encode_offsets(tokenizer, stream.text)
        query_texts = [query.text for query in stream.queries]
        query_embeddings = embed_texts(
            embedder, query_texts, query=True, model_name=BGE_MODEL, batch_size=32
        )
        for method in METHODS:
            spans = result["methods"][method]["spans"]
            chunks = token_chunks(stream.text, offsets, spans)
            chunk_embeddings = embed_texts(
                embedder, chunks, query=False, model_name=BGE_MODEL, batch_size=32
            )
            dense = query_embeddings @ chunk_embeddings.T
            for query_index, query in enumerate(stream.queries):
                rankings = {
                    "bge": np.argsort(-dense[query_index], kind="stable").tolist(),
                    "bm25": np.argsort(-bm25_scores(query.text, chunks), kind="stable").tolist(),
                }
                for retriever, rank in rankings.items():
                    selected = ranked_budget(rank, spans)
                    metrics = retrieval_metrics(
                        selected, spans, result["gold_spans"], query.relevant_indices
                    )
                    rows.append(
                        {
                            "domain": stream.domain,
                            "stream_id": stream.stream_id,
                            "query_id": query.query_id,
                            "method": method,
                            "retriever": retriever,
                            **metrics,
                        }
                    )
    return rows


def stream_means(
    rows: Sequence[dict[str, Any]], metric: str, *, retriever: str | None = None
) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        if retriever is not None and row.get("retriever") != retriever:
            continue
        grouped[(str(row["domain"]), str(row["stream_id"]), str(row["method"]))].append(
            float(row[metric])
        )
    output: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for (domain, stream_id, method), values in grouped.items():
        output[domain][stream_id][method] = statistics.fmean(values)
    return output


def stratified_samples(
    domains: dict[str, dict[str, Any]], *, samples: int, seed: int
) -> list[list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    stream_ids = {domain: sorted(streams) for domain, streams in domains.items()}
    return [
        [
            (domain, str(stream_id))
            for domain, values in stream_ids.items()
            for stream_id in rng.choice(values, size=len(values), replace=True)
        ]
        for _ in range(samples)
    ]


def summarize_family(
    rows: Sequence[dict[str, Any]],
    metrics: Sequence[str],
    *,
    family: str,
    retriever: str | None,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary = []
    assessments: dict[str, Any] = {}
    for metric_index, metric in enumerate(metrics):
        values = stream_means(rows, metric, retriever=retriever)
        sampled = stratified_samples(values, samples=samples, seed=seed + metric_index)
        higher_is_better = metric != "count_abs_error"

        def best(local: dict[str, float], methods: Sequence[str]) -> float:
            candidates = [local[method] for method in methods]
            return max(candidates) if higher_is_better else min(candidates)

        def advantage(local: dict[str, float], left: Sequence[str], right: Sequence[str]) -> float:
            if higher_is_better:
                return best(local, left) - best(local, right)
            return best(local, right) - best(local, left)

        def method_mean(method: str, selection: Sequence[tuple[str, str]] | None = None) -> float:
            chosen = selection or [
                (domain, stream_id) for domain, streams in values.items() for stream_id in streams
            ]
            return statistics.fmean(values[domain][stream_id][method] for domain, stream_id in chosen)

        for method in METHODS:
            replicates = [method_mean(method, selection) for selection in sampled]
            summary.append(
                {
                    "family": family,
                    "retriever": retriever or "",
                    "method": method,
                    "metric": metric,
                    "mean": method_mean(method),
                    "ci_low": float(np.quantile(replicates, 0.025)),
                    "ci_high": float(np.quantile(replicates, 0.975)),
                    "streams": sum(len(streams) for streams in values.values()),
                }
            )
        differences = []
        rr_differences = []
        for selection in sampled:
            method_values = {method: method_mean(method, selection) for method in METHODS}
            differences.append(advantage(method_values, COUNTERFACTUAL, CONVENTIONAL))
            rr_differences.append(
                method_values["right_reset"] - best(method_values, CONVENTIONAL)
                if higher_is_better
                else best(method_values, CONVENTIONAL) - method_values["right_reset"]
            )
        point_values = {method: method_mean(method) for method in METHODS}
        domain_differences = {}
        for domain, streams in values.items():
            selection = [(domain, stream_id) for stream_id in streams]
            local = {method: method_mean(method, selection) for method in METHODS}
            domain_differences[domain] = advantage(local, COUNTERFACTUAL, CONVENTIONAL)
        rr_domains = {}
        for domain, streams in values.items():
            selection = [(domain, stream_id) for stream_id in streams]
            local = {method: method_mean(method, selection) for method in METHODS}
            rr_domains[domain] = (
                local["right_reset"] - best(local, CONVENTIONAL)
                if higher_is_better
                else best(local, CONVENTIONAL) - local["right_reset"]
            )
        counterfactual_best = (
            max(COUNTERFACTUAL, key=point_values.get)
            if higher_is_better
            else min(COUNTERFACTUAL, key=point_values.get)
        )
        conventional_best = (
            max(CONVENTIONAL, key=point_values.get)
            if higher_is_better
            else min(CONVENTIONAL, key=point_values.get)
        )
        assessments[metric] = {
            "counterfactual_best": counterfactual_best,
            "conventional_best": conventional_best,
            "selection_adjusted_delta": advantage(point_values, COUNTERFACTUAL, CONVENTIONAL),
            "ci_low": float(np.quantile(differences, 0.025)),
            "ci_high": float(np.quantile(differences, 0.975)),
            "domain_differences": domain_differences,
            "rr_delta": (
                point_values["right_reset"] - best(point_values, CONVENTIONAL)
                if higher_is_better
                else best(point_values, CONVENTIONAL) - point_values["right_reset"]
            ),
            "rr_ci_low": float(np.quantile(rr_differences, 0.025)),
            "rr_ci_high": float(np.quantile(rr_differences, 0.975)),
            "rr_domain_differences": rr_domains,
        }
    return summary, assessments


def summarize_all(
    boundary_rows: Sequence[dict[str, Any]],
    retrieval_rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary, boundary = summarize_family(
        boundary_rows,
        BOUNDARY_METRICS,
        family="boundary",
        retriever=None,
        samples=samples,
        seed=seed,
    )
    assessments = {"boundary": boundary, "retrieval": {}}
    for index, retriever in enumerate(("bge", "bm25")):
        local, assessment = summarize_family(
            retrieval_rows,
            RETRIEVAL_METRICS,
            family="retrieval",
            retriever=retriever,
            samples=samples,
            seed=seed + 100 + index * 20,
        )
        summary.extend(local)
        assessments["retrieval"][retriever] = assessment
    exact = boundary["exact_f1"]
    framework_gate = exact["ci_low"] > 0 and all(
        value > 0 for value in exact["domain_differences"].values()
    )
    rr_gate = exact["rr_delta"] > 0 and all(
        value > 0 for value in exact["rr_domain_differences"].values()
    )
    retrieval = [assessments["retrieval"][name]["token_f1_384"] for name in ("bge", "bm25")]
    operational_gate = all(value["selection_adjusted_delta"] >= 0 for value in retrieval) and any(
        value["ci_low"] > 0 for value in retrieval
    )
    assessments["gates"] = {
        "framework_gate": bool(framework_gate),
        "rr_gate": bool(rr_gate),
        "operational_gate": bool(operational_gate),
        "paper_gate": bool(framework_gate and operational_gate),
    }
    return summary, assessments


def write_report(
    path: Path,
    summary: Sequence[dict[str, Any]],
    assessments: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    keyed = {
        (row["family"], row["retriever"], row["method"], row["metric"]): row
        for row in summary
    }
    lines = [
        "# Open-count multi-domain record benchmark",
        "",
        f"- Streams: `{payload['streams']}`; records: `{payload['records']}`; queries: `{payload['queries']}`",
        f"- Records per stream: `{payload['record_count_min']}--{payload['record_count_max']}` (never supplied to methods)",
        f"- Mean adjacent BGE similarity: `{payload['mean_adjacent_similarity']:.4f}`",
        f"- Gold joins in candidate set: `{payload['candidate_gold_recall']:.4f}`",
        "",
        "## Boundary and reconstruction",
        "",
        "| Method | Exact F1 | F1 within 8 | Count error | Reconstruction F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = [keyed[("boundary", "", method, metric)] for metric in BOUNDARY_METRICS]
        lines.append(
            f"| `{method}` | {values[0]['mean']:.3f} [{values[0]['ci_low']:.3f}, {values[0]['ci_high']:.3f}] "
            f"| {values[1]['mean']:.3f} | {values[2]['mean']:.3f} | {values[3]['mean']:.3f} |"
        )
    for retriever in ("bge", "bm25"):
        lines.extend(
            [
                "",
                f"## {retriever.upper()} retrieval at 384 tokens",
                "",
                "| Method | Recall | Precision | F1 | Hit |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method in METHODS:
            values = [keyed[("retrieval", retriever, method, metric)] for metric in RETRIEVAL_METRICS]
            lines.append(
                f"| `{method}` | {values[0]['mean']:.3f} | {values[1]['mean']:.3f} "
                f"| {values[2]['mean']:.3f} [{values[2]['ci_low']:.3f}, {values[2]['ci_high']:.3f}] "
                f"| {values[3]['mean']:.3f} |"
            )
    exact = assessments["boundary"]["exact_f1"]
    lines.extend(
        [
            "",
            "## Frozen gates",
            "",
            f"- Exact-F1 framework delta: `{exact['selection_adjusted_delta']:.4f}` "
            f"[`{exact['ci_low']:.4f}`, `{exact['ci_high']:.4f}`]",
            f"- Exact-F1 domain deltas: `{json.dumps(exact['domain_differences'], sort_keys=True)}`",
        ]
    )
    for retriever in ("bge", "bm25"):
        value = assessments["retrieval"][retriever]["token_f1_384"]
        lines.append(
            f"- {retriever.upper()} retrieval-F1 framework delta: `{value['selection_adjusted_delta']:.4f}` "
            f"[`{value['ci_low']:.4f}`, `{value['ci_high']:.4f}`]"
        )
    for gate, passed in assessments["gates"].items():
        lines.append(f"- `{gate}`: **{passed}**")
    lines.extend(
        [
            "",
            "The benchmark uses controlled separator loss over real records and real qrels. It does not establish prevalence of this corruption pattern in production corpora.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def clear_memory(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/beir"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=Path("results/open_record_calibration_v2/calibration.json"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "summary.json").exists() and not args.resume:
        raise FileExistsError("completed output exists; pass --resume")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    device = resolved_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL, revision=CHUNKER_REVISION, local_files_only=args.local_files_only
    )
    calibration = None
    excluded_by_domain: dict[str, set[str]] = defaultdict(set)
    if args.phase == "evaluation":
        calibration = json.loads(args.calibration_path.read_text(encoding="utf-8"))
        if calibration["protocol_sha256"] != sha256_json(protocol):
            raise ValueError("calibration protocol hash differs from current protocol")
        for domain, values in calibration["selected_record_ids"].items():
            excluded_by_domain[domain].update(str(value) for value in values)

    split = "train" if args.phase == "calibration" else "test"
    stream_count = 5 if args.phase == "calibration" else 20
    print("[load] loading records and BGE", flush=True)
    embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
    streams: list[Stream] = []
    for domain in DOMAINS:
        records = load_domain_records(
            args.data_dir,
            domain,
            split,
            tokenizer,
            excluded_ids=excluded_by_domain[domain],
        )
        embeddings = embed_texts(
            embedder,
            [record.text for record in records],
            query=False,
            model_name=BGE_MODEL,
            batch_size=32,
        )
        local = group_records(
            records,
            embeddings,
            domain=domain,
            phase=args.phase,
            stream_count=stream_count,
            seed=args.seed,
        )
        streams.extend(local)
        print(f"[pack] {domain}: {len(records)} eligible, {len(local)} streams", flush=True)

    preregistration = {
        **protocol,
        "runtime": {
            "phase": args.phase,
            "split": split,
            "stream_ids": [stream.stream_id for stream in streams],
            "selected_record_ids": {
                domain: [
                    record.record_id
                    for stream in streams
                    if stream.domain == domain
                    for record in stream.records
                ]
                for domain in DOMAINS
            },
            "calibrated_penalties": None if calibration is None else calibration["penalties"],
            "calibration_sha256": None if calibration is None else sha256_file(args.calibration_path),
            "data_sha256": {
                domain: {
                    name: sha256_file(args.data_dir / domain / name)
                    for name in ("corpus.jsonl", "queries.jsonl", f"qrels/{split}.tsv")
                }
                for domain in DOMAINS
            },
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
        prereg_path.write_text(json.dumps(preregistration, indent=2, sort_keys=True) + "\n")
        (args.output_dir / "streams.json").write_text(
            json.dumps([serialize_stream(stream) for stream in streams], indent=2, sort_keys=True) + "\n"
        )

    embedding_scores: dict[str, dict[int, float]] = {}
    for stream in streams:
        ids, offsets = encode_offsets(tokenizer, stream.text)
        edges, _, _ = stream_candidate_edges(stream.text, offsets, window=24)
        embedding_scores[stream.stream_id] = embedding_boundary_scores(
            embedder, ids, offsets, stream.text, edges, window=64, batch_size=32
        )
    del embedder
    clear_memory(device)

    results_path = args.output_dir / "stream_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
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
            results[stream.stream_id] = score_stream(
                stream, backend, embedding_scores[stream.stream_id], seed=args.seed
            )
            results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
            clear_memory(device)
        del backend
        clear_memory(device)

    if args.phase == "calibration":
        penalties, curves = calibrate_penalties(results)
        calibration_payload = {
            "protocol_sha256": sha256_json(protocol),
            "penalties": penalties,
            "selected_record_ids": preregistration["runtime"]["selected_record_ids"],
            "streams": len(streams),
        }
        (args.output_dir / "calibration.json").write_text(
            json.dumps(calibration_payload, indent=2, sort_keys=True) + "\n"
        )
        write_csv(args.output_dir / "calibration_curves.csv", curves)
        boundary_rows = materialize_boundary_rows(results, penalties)
        write_csv(args.output_dir / "boundary_rows.csv", boundary_rows)
        results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        payload = {
            "phase": args.phase,
            "streams": len(streams),
            "records": sum(len(stream.records) for stream in streams),
            "penalties": penalties,
            "seconds": time.perf_counter() - start_time,
        }
        (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload, sort_keys=True), flush=True)
        return

    assert calibration is not None
    penalties = {method: float(value) for method, value in calibration["penalties"].items()}
    boundary_rows = materialize_boundary_rows(results, penalties)
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print("[retrieve] loading BGE", flush=True)
    embedder = load_embedder(BGE_MODEL, BGE_REVISION, device)
    retrieval_rows = evaluate_retrieval(streams, results, tokenizer, embedder)
    del embedder
    clear_memory(device)
    summary, assessments = summarize_all(
        boundary_rows,
        retrieval_rows,
        samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    write_csv(args.output_dir / "boundary_rows.csv", boundary_rows)
    write_csv(args.output_dir / "retrieval_rows.csv", retrieval_rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    (args.output_dir / "assessments.json").write_text(
        json.dumps(assessments, indent=2, sort_keys=True) + "\n"
    )
    record_counts = [len(stream.records) for stream in streams]
    payload = {
        "phase": args.phase,
        "streams": len(streams),
        "records": sum(record_counts),
        "queries": sum(len(stream.queries) for stream in streams),
        "record_count_min": min(record_counts),
        "record_count_max": max(record_counts),
        "mean_adjacent_similarity": statistics.fmean(
            value for stream in streams for value in stream.adjacent_similarities
        ),
        "candidate_gold_recall": statistics.fmean(
            float(result["candidate_gold_recall"]) for result in results.values()
        ),
        "gates": assessments["gates"],
        "seconds": time.perf_counter() - start_time,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_report(args.output_dir / "report.md", summary, assessments, payload)
    print(json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
