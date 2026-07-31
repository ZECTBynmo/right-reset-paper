"""Frozen cross-model cut-damage experiment for Right Reset."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any, Sequence
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn.functional as F

from right_reset.hidden import HFHiddenBackend
from right_reset.right_reset import RightResetConfig, right_reset_boundary_strengths


ORACLE_MODEL = "Qwen/Qwen3-4B-Base"
ORACLE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
EVALUATOR_MODEL = "Qwen/Qwen2.5-0.5B"
EVALUATOR_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str
    url: str


@dataclass(frozen=True)
class TextChunk:
    source: str
    kind: str
    index: int
    text: str

    @property
    def doc_id(self) -> str:
        return f"{self.source}:{self.index}"


SOURCES = (
    SourceSpec("alice", "fiction", "https://www.gutenberg.org/files/11/11-0.txt"),
    SourceSpec("sherlock", "fiction", "https://www.gutenberg.org/files/1661/1661-0.txt"),
    SourceSpec("frankenstein", "fiction", "https://www.gutenberg.org/files/84/84-0.txt"),
    SourceSpec("federalist", "argumentative", "https://www.gutenberg.org/files/18/18-0.txt"),
    SourceSpec("constitution", "legal", "https://www.gutenberg.org/files/5/5-0.txt"),
    SourceSpec(
        "python_controlflow",
        "technical",
        "https://raw.githubusercontent.com/python/cpython/"
        "87e5aac5ec85939cbd7623c0d7b4acc3cffd14ef/Doc/tutorial/controlflow.rst",
    ),
)


DEPENDENT_STARTS = {
    "and",
    "but",
    "however",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "they",
    "their",
    "them",
    "he",
    "his",
    "she",
    "her",
    "such",
    "then",
    "therefore",
    "thus",
    "which",
    "who",
    "whose",
}


METHODS = (
    "right_reset",
    "local_text_ridge",
    "position_ridge",
    "embedding_drop",
    "adjacent_hidden_distance",
    "boundary_surprisal",
    "dependency_heuristic",
    "punctuation",
    "sentence",
    "paragraph",
    "random_seeded",
)


def stable_hash(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def clean_source_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    start = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*", text, re.I)
    end = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*", text, re.I)
    if start:
        text = text[start.end() :]
    if end:
        text = text[: end.start()]
    text = re.sub(r"[ \u00a0]+", " ", text)
    text = re.sub(r"\n[ \n]{3,}", "\n\n", text)
    return text.strip()


def fetch_sources(cache_dir: Path, specs: Sequence[SourceSpec]) -> list[dict[str, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []
    for spec in specs:
        path = cache_dir / f"{spec.name}.txt"
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            request = Request(spec.url, headers={"User-Agent": "right-reset-cut-damage/0.2"})
            with urlopen(request, timeout=30) as response:
                raw = response.read()
            text = clean_source_text(raw.decode("utf-8", errors="replace"))
            path.write_text(text, encoding="utf-8")
        records.append({**asdict(spec), "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()})
    return records


def paragraphs(text: str) -> list[str]:
    values = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n+", text)]
    return [value for value in values if len(value) >= 100 and re.search(r"[A-Za-z]", value)]


def split_to_token_limit(tokenizer: Any, text: str, max_tokens: int) -> list[str]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if len(ids) <= max_tokens:
        return [text]
    pieces = []
    for start in range(0, len(ids), max_tokens):
        local = offsets[start : start + max_tokens]
        if local:
            pieces.append(text[int(local[0][0]) : int(local[-1][1])].strip())
    return [piece for piece in pieces if piece]


def packed_chunks(tokenizer: Any, text: str, max_tokens: int) -> list[str]:
    units: list[str] = []
    for paragraph in paragraphs(text):
        units.extend(split_to_token_limit(tokenizer, paragraph, max_tokens))

    output: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = "\n\n".join([*current, unit])
        count = len(tokenizer(candidate, add_special_tokens=False)["input_ids"])
        if current and count > max_tokens:
            output.append("\n\n".join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        output.append("\n\n".join(current))
    return [chunk for chunk in output if len(tokenizer(chunk, add_special_tokens=False)["input_ids"]) >= 64]


def choose_chunks(
    tokenizer: Any,
    source_records: list[dict[str, str]],
    *,
    max_tokens: int,
    chunks_per_source: int,
) -> list[TextChunk]:
    selected: list[TextChunk] = []
    for source in source_records:
        candidates = packed_chunks(tokenizer, source["text"], max_tokens)
        if len(candidates) < chunks_per_source:
            raise RuntimeError(f"{source['name']} produced only {len(candidates)} usable chunks")
        positions = np.linspace(0, len(candidates) - 1, chunks_per_source + 2)[1:-1]
        indices = sorted({int(round(position)) for position in positions})
        if len(indices) != chunks_per_source:
            indices = list(range(chunks_per_source))
        for local_index, candidate_index in enumerate(indices):
            selected.append(
                TextChunk(
                    source=source["name"],
                    kind=source["kind"],
                    index=local_index,
                    text=candidates[candidate_index],
                )
            )
    return selected


def encode_with_offsets(backend: HFHiddenBackend, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    encoded = backend.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    return ids, offsets


def previous_nonspace(text: str, position: int) -> str:
    cursor = min(position, len(text)) - 1
    while cursor >= 0 and text[cursor].isspace():
        cursor -= 1
    return "" if cursor < 0 else text[cursor]


def next_nonspace(text: str, position: int) -> str:
    cursor = max(0, position)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return "" if cursor >= len(text) else text[cursor]


def first_word(text: str) -> str:
    match = re.search(r"[A-Za-z]+", text)
    return "" if match is None else match.group(0).lower()


def char_ngrams(text: str, minimum: int = 2, maximum: int = 4) -> list[str]:
    padded = f" {text.lower()} "
    output: list[str] = []
    for size in range(minimum, maximum + 1):
        output.extend(padded[index : index + size] for index in range(len(padded) - size + 1))
    return output


def local_features(
    text: str,
    offsets: list[tuple[int, int]],
    edge: int,
) -> tuple[list[float], list[str], dict[str, Any]]:
    left_end = offsets[edge][1]
    right_start = offsets[edge + 1][0]
    gap = text[left_end:right_start]
    previous = previous_nonspace(text, left_end)
    following = next_nonspace(text, right_start)
    right_context = text[right_start : min(len(text), right_start + 96)]
    left_context = text[max(0, left_end - 96) : left_end]
    word = first_word(right_context)
    paragraph = int("\n\n" in gap or gap.count("\n") >= 2)
    line = int("\n" in gap)
    sentence = int(previous in ".?!" and (not following or following.isupper() or following in "\"'([{"))
    punctuation = int(previous in ".?!;:," or line)
    position = float((edge + 1) / max(1, len(offsets)))
    dense = [
        1.0,
        position,
        position * position,
        float(len(gap)),
        float(gap.count("\n")),
        float(previous in ".?!"),
        float(previous in ",;:"),
        float(paragraph),
        float(line),
        float(sentence),
        float(punctuation),
        float(following.isupper()),
        float(following.islower()),
        float(following.isdigit()),
        float(word in DEPENDENT_STARTS),
        float(len(text[offsets[edge][0] : offsets[edge][1]])),
        float(len(text[offsets[edge + 1][0] : offsets[edge + 1][1]])),
    ]
    grams = [f"L:{gram}" for gram in char_ngrams(left_context[-48:])]
    grams += [f"R:{gram}" for gram in char_ngrams(right_context[:48])]
    grams += [f"P:{previous}", f"N:{following}", f"W:{word}"]
    labels = {
        "position": position,
        "paragraph": paragraph,
        "sentence": sentence,
        "punctuation": punctuation,
        "dependency_heuristic": int(word not in DEPENDENT_STARTS),
        "left_context": left_context.replace("\n", "\\n"),
        "right_context": right_context.replace("\n", "\\n"),
    }
    return dense, grams, labels


@torch.no_grad()
def next_token_nll(backend: HFHiddenBackend, ids: torch.Tensor) -> torch.Tensor:
    model_ids = ids.to(device=backend.device, dtype=torch.long).unsqueeze(0)
    logits = backend.model(input_ids=model_ids, use_cache=False).logits[0, :-1].detach().cpu().float()
    return F.cross_entropy(logits, ids[1:], reduction="none")


@torch.no_grad()
def evaluator_cut_damage(
    evaluator: HFHiddenBackend,
    ids: torch.Tensor,
    edges: list[int],
    *,
    window: int,
    skip: int,
    batch_size: int,
    preserve_positions: bool,
) -> dict[int, float]:
    if window <= skip + 1:
        raise ValueError("damage evaluation requires window > skip + 1")
    full_nll = next_token_nll(evaluator, ids)
    output: dict[int, float] = {}
    for batch_start in range(0, len(edges), batch_size):
        batch_edges = edges[batch_start : batch_start + batch_size]
        batch_ids = torch.stack([ids[edge + 1 : edge + 1 + window] for edge in batch_edges]).to(
            device=evaluator.device,
            dtype=torch.long,
        )
        position_ids = None
        if preserve_positions:
            position_ids = torch.stack(
                [torch.arange(edge + 1, edge + 1 + window) for edge in batch_edges]
            ).to(device=evaluator.device, dtype=torch.long)
        logits = evaluator.model(
            input_ids=batch_ids,
            position_ids=position_ids,
            use_cache=False,
        ).logits.detach().cpu().float()
        reset_logits = logits[:, skip : window - 1]
        reset_targets = batch_ids.detach().cpu()[:, skip + 1 : window]
        reset_nll = F.cross_entropy(
            reset_logits.reshape(-1, reset_logits.size(-1)),
            reset_targets.reshape(-1),
            reduction="none",
        ).reshape(len(batch_edges), -1)
        for row, edge in enumerate(batch_edges):
            right_start = edge + 1
            full_slice = full_nll[right_start + skip : right_start + window - 1]
            output[edge] = float((reset_nll[row] - full_slice).mean().item())
    return output


def cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(1.0 - F.cosine_similarity(left.float(), right.float(), dim=0, eps=1.0e-6).item())


@torch.no_grad()
def score_chunk(
    oracle: HFHiddenBackend,
    evaluator: HFHiddenBackend,
    chunk: TextChunk,
    args: argparse.Namespace,
    resolved_layer: int,
) -> tuple[list[dict[str, Any]], list[list[float]], list[list[str]], dict[str, Any]]:
    ids, offsets = encode_with_offsets(oracle, chunk.text)
    evaluator_ids = evaluator.tokenize(chunk.text)
    if not torch.equal(ids, evaluator_ids):
        raise RuntimeError(f"tokenizer mismatch for {chunk.doc_id}")
    if int(ids.numel()) > int(args.max_tokens):
        ids = ids[: int(args.max_tokens)]
        offsets = offsets[: int(args.max_tokens)]
    full_hidden = oracle.hidden_for_ids(ids, layer=resolved_layer)
    rr = right_reset_boundary_strengths(
        backend=oracle,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=resolved_layer,
            reset_window_tokens=int(args.window),
            reset_skip_first=int(args.skip),
            reset_batch_size=int(args.oracle_batch_size),
            require_full_window=True,
            position_mode="preserve",
        ),
    )
    candidate_edges = [
        edge
        for edge, valid in enumerate(rr.valid)
        if valid and edge + 1 >= int(args.min_prefix_tokens)
    ]
    damage = evaluator_cut_damage(
        evaluator,
        ids,
        candidate_edges,
        window=int(args.window),
        skip=int(args.skip),
        batch_size=int(args.evaluator_batch_size),
        preserve_positions=True,
    )
    oracle_nll = next_token_nll(oracle, ids)
    hidden = full_hidden[0] if full_hidden.dim() == 3 else full_hidden
    embeddings = oracle.model.get_input_embeddings()(ids.to(oracle.device)).detach().cpu().float()

    rows: list[dict[str, Any]] = []
    dense_rows: list[list[float]] = []
    gram_rows: list[list[str]] = []
    baseline_window = max(2, int(args.baseline_window))
    for edge in candidate_edges:
        boundary = edge + 1
        left_embedding = embeddings[max(0, boundary - baseline_window) : boundary].mean(dim=0)
        right_embedding = embeddings[boundary : min(len(ids), boundary + baseline_window)].mean(dim=0)
        dense, grams, labels = local_features(chunk.text, offsets, edge)
        random_score = random.Random(stable_hash(f"{chunk.doc_id}:{edge}:{args.seed}")).random()
        rows.append(
            {
                "source": chunk.source,
                "kind": chunk.kind,
                "doc_id": chunk.doc_id,
                "edge": edge,
                "boundary_token": boundary,
                "cut_damage": damage[edge],
                "right_reset": float(rr.strength[edge]),
                "embedding_drop": cosine_distance(left_embedding, right_embedding),
                "adjacent_hidden_distance": cosine_distance(hidden[edge], hidden[edge + 1]),
                "boundary_surprisal": float(oracle_nll[edge].item()),
                "random_seeded": random_score,
                **labels,
            }
        )
        dense_rows.append(dense)
        gram_rows.append(grams)
    return rows, dense_rows, gram_rows, {
        "source": chunk.source,
        "kind": chunk.kind,
        "doc_id": chunk.doc_id,
        "tokens": int(ids.numel()),
        "candidate_boundaries": len(rows),
    }


def build_feature_matrix(
    dense_rows: list[list[float]],
    gram_rows: list[list[str]],
    *,
    hash_bins: int,
) -> np.ndarray:
    dense_width = len(dense_rows[0])
    matrix = np.zeros((len(dense_rows), dense_width + hash_bins), dtype=np.float64)
    for row_index, dense in enumerate(dense_rows):
        matrix[row_index, :dense_width] = np.asarray(dense, dtype=np.float64)
        for gram in gram_rows[row_index]:
            digest = stable_hash(gram)
            column = dense_width + digest % hash_bins
            sign = 1.0 if ((digest >> 11) & 1) == 0 else -1.0
            matrix[row_index, column] += sign
    return matrix


def ridge_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1.0e-8] = 1.0
    mean[0] = 0.0
    std[0] = 1.0
    train = (train_x - mean) / std
    test = (test_x - mean) / std
    penalty = np.eye(train.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ train_y)
    return test @ weights


def add_cross_source_predictions(
    rows: list[dict[str, Any]],
    matrix: np.ndarray,
    *,
    alpha: float,
) -> None:
    targets = np.asarray([float(row["cut_damage"]) for row in rows], dtype=np.float64)
    local_predictions = np.full(len(rows), np.nan, dtype=np.float64)
    position_predictions = np.full(len(rows), np.nan, dtype=np.float64)
    sources = sorted({str(row["source"]) for row in rows})
    for source in sources:
        test_indices = np.asarray([index for index, row in enumerate(rows) if row["source"] == source])
        train_indices = np.asarray([index for index, row in enumerate(rows) if row["source"] != source])
        if len(train_indices) == 0:
            raise ValueError("cross-source prediction requires at least two sources")
        local_predictions[test_indices] = ridge_predict(
            matrix[train_indices],
            targets[train_indices],
            matrix[test_indices],
            alpha=alpha,
        )
        position_predictions[test_indices] = ridge_predict(
            matrix[train_indices, :3],
            targets[train_indices],
            matrix[test_indices, :3],
            alpha=alpha,
        )
    if not np.isfinite(local_predictions).all() or not np.isfinite(position_predictions).all():
        raise RuntimeError("cross-source predictions contain non-finite values")
    for index, row in enumerate(rows):
        row["local_text_ridge"] = float(-local_predictions[index])
        row["position_ridge"] = float(-position_predictions[index])


def average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and array[order[end]] == array[order[cursor]]:
            end += 1
        ranks[order[cursor:end]] = (cursor + end - 1) / 2.0
        cursor = end
    return ranks


def pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if len(x) < 3 or float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    return pearson(average_ranks(left), average_ranks(right))


def safe_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    ranks = average_ranks(scores) + 1.0
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = float(ranks[y == 1].sum())
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def per_document_correlations(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for doc_id in sorted({str(row["doc_id"]) for row in rows}):
        local = [row for row in rows if row["doc_id"] == doc_id]
        value = spearman(
            [float(row[method]) for row in local],
            [-float(row["cut_damage"]) for row in local],
        )
        # A constant score ranks no boundaries and therefore gets zero credit.
        # Retaining the document prevents selective omission from inflating a baseline.
        output[doc_id] = 0.0 if value is None else value
    return output


def bootstrap_mean_ci(values: Sequence[float], *, samples: int, seed: int) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        raise ValueError("cannot bootstrap an empty sample")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        means[index] = rng.choice(array, size=len(array), replace=True).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def source_cluster_bootstrap_ci(
    values_by_doc: dict[str, float],
    source_by_doc: dict[str, str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    sources = sorted(set(source_by_doc.values()))
    if len(sources) < 2:
        raise ValueError("source-cluster bootstrap requires at least two sources")
    docs_by_source = {
        source: [doc for doc, value in source_by_doc.items() if value == source]
        for source in sources
    }
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled_sources = rng.choice(sources, size=len(sources), replace=True)
        values = [values_by_doc[doc] for source in sampled_sources for doc in docs_by_source[source]]
        means[index] = statistics.fmean(values)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def best_baseline_delta_ci(
    correlations: dict[str, dict[str, float]],
    source_by_doc: dict[str, str],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    sources = sorted(set(source_by_doc.values()))
    docs_by_source = {
        source: [doc for doc, value in source_by_doc.items() if value == source]
        for source in sources
    }
    baselines = [method for method in METHODS if method != "right_reset"]
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled_sources = rng.choice(sources, size=len(sources), replace=True)
        docs = [doc for source in sampled_sources for doc in docs_by_source[source]]
        rr_mean = statistics.fmean(correlations["right_reset"][doc] for doc in docs)
        best_mean = max(
            statistics.fmean(correlations[method][doc] for doc in docs)
            for method in baselines
        )
        deltas[index] = rr_mean - best_mean
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def top_bottom_damage(rows: list[dict[str, Any]], method: str) -> float | None:
    effects = []
    for doc_id in sorted({str(row["doc_id"]) for row in rows}):
        local = sorted(
            [row for row in rows if row["doc_id"] == doc_id],
            key=lambda row: float(row[method]),
        )
        count = max(1, len(local) // 4)
        low_score_damage = statistics.fmean(float(row["cut_damage"]) for row in local[:count])
        high_score_damage = statistics.fmean(float(row["cut_damage"]) for row in local[-count:])
        effects.append(low_score_damage - high_score_damage)
    return None if not effects else float(statistics.fmean(effects))


def summarize_methods(
    rows: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    damage = np.asarray([float(row["cut_damage"]) for row in rows], dtype=np.float64)
    low_threshold = float(np.quantile(damage, 0.25))
    low_labels = [int(value <= low_threshold) for value in damage]
    source_by_doc = {
        str(row["doc_id"]): str(row["source"])
        for row in rows
    }
    summary = []
    correlations_by_method: dict[str, dict[str, float]] = {}
    for method_index, method in enumerate(METHODS):
        doc_values = per_document_correlations(rows, method)
        correlations_by_method[method] = doc_values
        values = list(doc_values.values())
        low, high = source_cluster_bootstrap_ci(
            doc_values,
            source_by_doc,
            samples=bootstrap_samples,
            seed=seed + method_index,
        )
        scores = [float(row[method]) for row in rows]
        summary.append(
            {
                "method": method,
                "documents": len(values),
                "mean_document_spearman": statistics.fmean(values),
                "spearman_ci_low": low,
                "spearman_ci_high": high,
                "pooled_spearman": spearman(scores, (-damage).tolist()),
                "low_damage_auc": safe_auc(low_labels, scores),
                "top_bottom_damage_reduction": top_bottom_damage(rows, method),
            }
        )

    rr = next(row for row in summary if row["method"] == "right_reset")
    baselines = [row for row in summary if row["method"] != "right_reset"]
    best_baseline = max(baselines, key=lambda row: float(row["mean_document_spearman"]))
    baseline_name = str(best_baseline["method"])
    shared_docs = sorted(
        set(correlations_by_method["right_reset"])
        & set(correlations_by_method[baseline_name])
    )
    differences = [
        correlations_by_method["right_reset"][doc] - correlations_by_method[baseline_name][doc]
        for doc in shared_docs
    ]
    delta_low, delta_high = best_baseline_delta_ci(
        correlations_by_method,
        source_by_doc,
        samples=bootstrap_samples,
        seed=seed + 1000,
    )
    source_signs = {}
    for source in sorted({str(row["source"]) for row in rows}):
        doc_ids = {str(row["doc_id"]) for row in rows if row["source"] == source}
        values = [
            correlations_by_method["right_reset"][doc]
            for doc in doc_ids
            if doc in correlations_by_method["right_reset"]
        ]
        source_signs[source] = None if not values else statistics.fmean(values)
    positive_sources = sum(value is not None and value > 0.0 for value in source_signs.values())
    required_sources = math.ceil(0.8 * len(source_signs))
    assessment = {
        "primary_metric": "mean per-document Spearman(score, -cross-model cut NLL damage)",
        "right_reset": float(rr["mean_document_spearman"]),
        "right_reset_ci": [float(rr["spearman_ci_low"]), float(rr["spearman_ci_high"])],
        "best_baseline": baseline_name,
        "best_baseline_value": float(best_baseline["mean_document_spearman"]),
        "paired_delta": statistics.fmean(differences),
        "paired_delta_ci": [delta_low, delta_high],
        "source_correlations": source_signs,
        "positive_sources": positive_sources,
        "required_positive_sources": required_sources,
    }
    assessment["passes_frozen_automated_criteria"] = bool(
        assessment["right_reset"] >= 0.20
        and assessment["right_reset_ci"][0] > 0.0
        and assessment["paired_delta"] >= 0.05
        and assessment["paired_delta_ci"][0] > 0.0
        and positive_sources >= required_sources
    )
    return summary, assessment


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_annotation_packet(
    output_dir: Path,
    rows: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    target = min(max(0, int(count)), len(rows))
    pools: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        pools.setdefault(str(row["doc_id"]), []).append(row)
    for pool in pools.values():
        rng.shuffle(pool)

    selected: list[dict[str, Any]] = []
    doc_ids = sorted(pools)
    while len(selected) < target:
        progressed = False
        for doc_id in doc_ids:
            if pools[doc_id]:
                selected.append(pools[doc_id].pop())
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
    rng.shuffle(selected)

    packet = []
    key = []
    for index, row in enumerate(selected):
        annotation_id = f"CD-{index + 1:04d}"
        packet.append(
            {
                "annotation_id": annotation_id,
                "source": row["source"],
                "left_context": row["left_context"],
                "right_context": row["right_context"],
                "self_contained_0_or_1": "",
                "cut_damage_1_to_5": "",
                "notes": "",
            }
        )
        key.append(
            {
                "annotation_id": annotation_id,
                "doc_id": row["doc_id"],
                "edge": row["edge"],
                "boundary_token": row["boundary_token"],
            }
        )
    write_csv(output_dir / "human_annotation_blind.csv", packet)
    write_csv(output_dir / "human_annotation_key.csv", key)
    rubric = """# Blinded Cut-Damage Annotation

For each row, imagine the right context begins a retrieved chunk and the left
context is unavailable.

- `self_contained_0_or_1`: 1 if the right context can be interpreted correctly
  without the omitted left context; otherwise 0.
- `cut_damage_1_to_5`: 1 = standalone; 2 = minor context helps; 3 = meaningful
  ambiguity; 4 = strongly context-dependent; 5 = an uninterpretable fragment.
- Judge semantic dependence, not whether the prose starts elegantly.
- Do not infer or search for the chunking method; rows are method-blind.
"""
    (output_dir / "human_annotation_rubric.md").write_text(rubric, encoding="utf-8")


def preregistration(
    args: argparse.Namespace,
    source_records: Sequence[dict[str, str]],
) -> dict[str, Any]:
    return {
        "protocol": "right_reset_cut_damage.v1",
        "status": "frozen_before_scoring",
        "hypothesis": "Higher RR similarity predicts lower behavioral damage when the prefix is removed.",
        "primary_metric": "Mean per-document Spearman(RR, negative cross-model cut NLL damage).",
        "oracle": {
            "model": args.oracle_model,
            "revision": args.oracle_revision,
            "normalized_layer_depth": args.layer_depth,
            "window": args.window,
            "skip": args.skip,
            "position_mode": "preserve",
            "require_full_window": True,
        },
        "evaluator": {
            "model": args.evaluator_model,
            "revision": args.evaluator_revision,
            "target": "mean suffix NLL increase under prefix removal",
        },
        "sampling": {
            "sources": [
                {key: value for key, value in source.items() if key != "text"}
                for source in source_records
            ],
            "chunks_per_source": args.chunks_per_source,
            "max_tokens": args.max_tokens,
            "min_prefix_tokens": args.min_prefix_tokens,
        },
        "baselines": list(METHODS[1:]),
        "controls": [
            "full and reset suffix token IDs are identical",
            "full right windows only",
            "positions preserved",
            "cross-source predictions for learned text baselines",
            "per-document correlations",
            "source-cluster bootstrap confidence intervals",
        ],
        "automated_success_criteria": {
            "right_reset_mean_document_spearman_at_least": 0.20,
            "right_reset_ci_low_above": 0.0,
            "paired_gain_over_best_baseline_at_least": 0.05,
            "paired_gain_ci_low_above": 0.0,
            "positive_source_fraction_at_least": 0.80,
        },
        "paper_gate": "Automated criteria plus blinded human annotations showing the same ordering.",
        "seed": args.seed,
    }


def write_report(
    path: Path,
    payload: dict[str, Any],
    method_summary: list[dict[str, Any]],
) -> None:
    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.3f}"

    assessment = payload["assessment"]
    lines = [
        "# Right Reset Cut-Damage Experiment",
        "",
        f"- Oracle: `{payload['oracle']['model']}` at layer `{payload['oracle']['resolved_layer']}`",
        f"- Evaluator: `{payload['evaluator']['model']}`",
        f"- Documents: `{payload['documents']}`; candidate boundaries: `{payload['boundaries']}`",
        f"- Automated frozen criteria passed: `{assessment['passes_frozen_automated_criteria']}`",
        "",
        "## Method comparison",
        "",
        "| Method | Mean doc Spearman | 95% CI | Pooled Spearman | Low-damage AUC | Damage reduction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        method_summary,
        key=lambda item: float(item["mean_document_spearman"]),
        reverse=True,
    ):
        lines.append(
            f"| `{row['method']}` | {fmt(row['mean_document_spearman'])} | "
            f"[{fmt(row['spearman_ci_low'])}, {fmt(row['spearman_ci_high'])}] | "
            f"{fmt(row['pooled_spearman'])} | {fmt(row['low_damage_auc'])} | "
            f"{fmt(row['top_bottom_damage_reduction'])} |"
        )
    lines.extend(
        [
            "",
            "## Frozen assessment",
            "",
            f"- RR primary metric: `{assessment['right_reset']:.3f}`; CI `{assessment['right_reset_ci']}`",
            f"- Best baseline: `{assessment['best_baseline']}` at `{assessment['best_baseline_value']:.3f}`",
            f"- Paired RR gain: `{assessment['paired_delta']:.3f}`; CI `{assessment['paired_delta_ci']}`",
            f"- Positive sources: `{assessment['positive_sources']}/{len(assessment['source_correlations'])}`",
            "",
            "## Interpretation rule",
            "",
            "This automated target is cross-model behavioral evidence, not the final semantic-closure result. "
            "The paper gate remains closed until the blinded human annotation packet reproduces the ordering.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen external cut-damage experiment for Right Reset.")
    parser.add_argument("--oracle-model", default=ORACLE_MODEL)
    parser.add_argument("--oracle-revision", default=ORACLE_REVISION)
    parser.add_argument("--evaluator-model", default=EVALUATOR_MODEL)
    parser.add_argument("--evaluator-revision", default=EVALUATOR_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cut_damage"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cut_damage_qwen3"))
    parser.add_argument("--max-sources", type=int, default=len(SOURCES))
    parser.add_argument("--chunks-per-source", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--min-prefix-tokens", type=int, default=16)
    parser.add_argument("--layer-depth", type=float, default=0.75)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--oracle-batch-size", type=int, default=8)
    parser.add_argument("--evaluator-batch-size", type=int, default=32)
    parser.add_argument("--baseline-window", type=int, default=8)
    parser.add_argument("--hash-bins", type=int, default=256)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--annotation-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260709)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 2 <= int(args.max_sources) <= len(SOURCES):
        raise ValueError(f"max_sources must be between 2 and {len(SOURCES)}")
    if int(args.chunks_per_source) < 1:
        raise ValueError("chunks_per_source must be positive")
    if int(args.min_prefix_tokens) < 1:
        raise ValueError("min_prefix_tokens must be positive")
    if int(args.skip) < 0:
        raise ValueError("skip must be non-negative")
    if int(args.window) <= int(args.skip) + 1:
        raise ValueError("window must be greater than skip + 1")
    if int(args.max_tokens) < max(64, int(args.min_prefix_tokens) + int(args.window)):
        raise ValueError("max_tokens must be at least 64 and accommodate prefix plus window")
    if not 0.0 < float(args.layer_depth) <= 1.0:
        raise ValueError("layer_depth must be in (0, 1]")
    if int(args.oracle_batch_size) < 1 or int(args.evaluator_batch_size) < 1:
        raise ValueError("batch sizes must be positive")
    if int(args.baseline_window) < 1 or int(args.hash_bins) < 1:
        raise ValueError("baseline_window and hash_bins must be positive")
    if float(args.ridge_alpha) <= 0.0:
        raise ValueError("ridge_alpha must be positive")
    if int(args.bootstrap_samples) < 1:
        raise ValueError("bootstrap_samples must be positive")
    if int(args.annotation_count) < 0:
        raise ValueError("annotation_count must be non-negative")


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_records = fetch_sources(args.cache_dir, SOURCES[: args.max_sources])
    frozen = preregistration(args, source_records)
    prereg_path = args.output_dir / "preregistration.json"
    if prereg_path.exists():
        existing = json.loads(prereg_path.read_text(encoding="utf-8"))
        if existing != frozen:
            raise RuntimeError("existing preregistration does not match this run configuration")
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
    num_layers = int(getattr(oracle.model.config, "num_hidden_layers"))
    resolved_layer = max(1, min(num_layers, int(round(float(args.layer_depth) * num_layers))))
    chunks = choose_chunks(
        oracle.tokenizer,
        source_records,
        max_tokens=int(args.max_tokens),
        chunks_per_source=int(args.chunks_per_source),
    )

    rows: list[dict[str, Any]] = []
    dense_rows: list[list[float]] = []
    gram_rows: list[list[str]] = []
    chunk_metas: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"[{index}/{len(chunks)}] {chunk.doc_id}", flush=True)
        local_rows, local_dense, local_grams, meta = score_chunk(
            oracle,
            evaluator,
            chunk,
            args,
            resolved_layer,
        )
        rows.extend(local_rows)
        dense_rows.extend(local_dense)
        gram_rows.extend(local_grams)
        chunk_metas.append(meta)
    if not rows:
        raise RuntimeError("no candidate boundaries were scored")

    matrix = build_feature_matrix(dense_rows, gram_rows, hash_bins=int(args.hash_bins))
    add_cross_source_predictions(
        rows,
        matrix,
        alpha=float(args.ridge_alpha),
    )
    method_summary, assessment = summarize_methods(
        rows,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    payload = {
        "format": "right_reset_cut_damage.v1",
        "oracle": {
            "model": args.oracle_model,
            "revision": args.oracle_revision,
            "resolved_layer": resolved_layer,
            "dtype": oracle.model_dtype,
        },
        "evaluator": {
            "model": args.evaluator_model,
            "revision": args.evaluator_revision,
            "dtype": evaluator.model_dtype,
        },
        "documents": len(chunks),
        "boundaries": len(rows),
        "chunk_metas": chunk_metas,
        "source_manifest": [
            {key: value for key, value in source.items() if key != "text"}
            for source in source_records
        ],
        "method_summary": method_summary,
        "assessment": assessment,
        "seconds": float(time.perf_counter() - started),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    write_csv(args.output_dir / "boundaries.csv", rows)
    write_csv(args.output_dir / "method_summary.csv", method_summary)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_annotation_packet(
        args.output_dir,
        rows,
        count=int(args.annotation_count),
        seed=int(args.seed),
    )
    write_report(args.output_dir / "report.md", payload, method_summary)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "documents": len(chunks),
                "boundaries": len(rows),
                "passes": assessment["passes_frozen_automated_criteria"],
                "seconds": payload["seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
