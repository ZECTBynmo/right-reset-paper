"""Run Right Reset and matched baselines on canonical Wiki-50.

Scoring is split into independent commands so only one large model is resident
at a time. Every document is checkpointed separately and contains no source
text.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import segeval
import torch
import torch.nn.functional as F

from experiments.model_utils import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embed_texts,
    encode_offsets,
    load_embedder,
    nearest_edge,
    resolved_device,
)
from experiments.run_ocr_curation_benchmark import atomic_json, clear_memory
from experiments.run_prompted_segmenter import MemoryWatchdog, require_memory_headroom
from right_reset.hidden import HFHiddenBackend
from right_reset.right_reset import RightResetConfig, right_reset_boundary_strengths

PROTOCOL_PATH = Path("experiments/wiki50_protocol_v2.json")
LAYER = 27
WINDOW = 24
SKIP = 1
BOOTSTRAP_SAMPLES = 10_000
SEED = 20260804
SCORE_METHODS = (
    "right_reset",
    "residual_jump",
    "local_hidden_distance",
    "bge_boundary",
    "lexical_cohesion",
)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_corpus(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        corpus = json.load(stream)
    if corpus.get("format") != "right_reset.wiki50_corpus.v1":
        raise ValueError(f"unsupported corpus format in {path}")
    return corpus


def document_text(document: dict[str, Any]) -> str:
    return " ".join(str(value) for value in document["sentences"])


def document_text_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256("\n".join(document["sentences"]).encode("utf-8")).hexdigest()


def sentence_end_positions(sentences: Sequence[str]) -> list[int]:
    positions: list[int] = []
    cursor = 0
    for index, sentence in enumerate(sentences):
        cursor += len(str(sentence))
        positions.append(cursor)
        if index + 1 < len(sentences):
            cursor += 1
    return positions


def sentence_token_edges(
    tokenizer: Any,
    document: dict[str, Any],
) -> tuple[str, torch.Tensor, list[tuple[int, int]], dict[int, int]]:
    text = document_text(document)
    ids, offsets = encode_offsets(tokenizer, text)
    mapping: dict[int, int] = {}
    for sentence_index, position in enumerate(
        sentence_end_positions(document["sentences"])[:-1]
    ):
        edge = nearest_edge(offsets, int(position))
        if edge is None:
            raise ValueError(
                f"{document['document_id']}: could not align sentence {sentence_index}"
            )
        mapping[int(sentence_index)] = int(edge)
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"{document['document_id']}: sentence edges are not unique")
    return text, ids, offsets, mapping


def cosine_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(left, right, dim=0)).item())


def passive_hidden_scores(
    hidden: torch.Tensor,
    sentence_edges: dict[int, int],
    *,
    window: int = WINDOW,
) -> dict[str, dict[int, float]]:
    if hidden.dim() == 3:
        hidden = hidden[0]
    output = {"residual_jump": {}, "local_hidden_distance": {}}
    token_count = int(hidden.shape[0])
    for sentence_index, edge in sentence_edges.items():
        boundary = int(edge) + 1
        left = hidden[max(0, boundary - int(window)) : boundary].mean(dim=0)
        right = hidden[boundary : min(token_count, boundary + int(window))].mean(dim=0)
        output["residual_jump"][int(sentence_index)] = cosine_distance(
            hidden[edge], hidden[edge + 1]
        )
        output["local_hidden_distance"][int(sentence_index)] = cosine_distance(
            left, right
        )
    return output


def _decoder_layers(backend: HFHiddenBackend) -> Sequence[torch.nn.Module]:
    for root in (backend.hidden_model, backend.model):
        for path in ("layers", "model.layers", "language_model.layers"):
            value: Any = root
            for part in path.split("."):
                value = getattr(value, part, None)
                if value is None:
                    break
            if isinstance(value, torch.nn.ModuleList):
                return value
    raise ValueError("could not locate decoder layers for memory-safe capture")


@torch.inference_mode()
def capture_layer_hidden(
    backend: HFHiddenBackend,
    ids: torch.Tensor,
    *,
    layer: int,
) -> torch.Tensor:
    """Capture one hidden layer without retaining every layer output."""

    index = int(layer) - 1
    layers = _decoder_layers(backend)
    if index < 0 or index >= len(layers):
        raise ValueError(f"hidden-state layer {layer} is outside the model")
    captured: dict[str, torch.Tensor] = {}

    def capture(
        _module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any
    ) -> None:
        value = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(value, torch.Tensor):
            raise TypeError("decoder layer did not return a tensor")
        captured["hidden"] = value.detach().cpu().float()

    handle = layers[index].register_forward_hook(capture)
    try:
        result = backend.hidden_model(
            input_ids=ids.to(backend.device).unsqueeze(0),
            output_hidden_states=False,
            use_cache=False,
        )
        del result
    finally:
        handle.remove()
    hidden = captured.get("hidden")
    if hidden is None:
        raise RuntimeError("decoder hook did not capture a hidden state")
    return hidden[0]


def validate_layer_capture(backend: HFHiddenBackend) -> float:
    ids = backend.tokenize(
        "A short validation passage. It contains two sentences for comparison."
    )
    expected = backend.hidden_for_ids(ids, layer=LAYER)[0]
    actual = capture_layer_hidden(backend, ids, layer=LAYER)
    difference = float((expected - actual).abs().max().item())
    if difference > 1.0e-5:
        raise ValueError(f"layer hook differs from hidden-state output by {difference}")
    del expected, actual
    clear_memory(str(backend.device))
    return difference


def score_qwen_document(
    backend: HFHiddenBackend,
    document: dict[str, Any],
) -> dict[str, Any]:
    _text, ids, _offsets, sentence_edges = sentence_token_edges(
        backend.tokenizer, document
    )
    started = time.perf_counter()
    full_hidden = capture_layer_hidden(backend, ids, layer=LAYER)
    eligible = [False] * max(0, int(ids.numel()) - 1)
    for edge in sentence_edges.values():
        eligible[int(edge)] = True
    rr = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=LAYER,
            reset_window_tokens=WINDOW,
            reset_skip_first=SKIP,
            reset_batch_size=8,
            require_full_window=False,
            position_mode="preserve",
        ),
        eligible_boundaries=tuple(eligible),
    )
    rr_scores: dict[int, float] = {}
    for sentence_index, edge in sentence_edges.items():
        value = rr.strength[edge]
        if value is None:
            raise ValueError(
                f"{document['document_id']}: RR could not score sentence {sentence_index}"
            )
        rr_scores[int(sentence_index)] = float(value)
    passive = passive_hidden_scores(full_hidden, sentence_edges)
    elapsed = time.perf_counter() - started
    del full_hidden, rr, ids
    return {
        "format": "right_reset.wiki50_scores.v1",
        "document_id": document["document_id"],
        "text_sha256": document_text_sha256(document),
        "sentence_count": len(document["sentences"]),
        "runtime_seconds": float(elapsed),
        "scores": {
            "right_reset": {str(k): v for k, v in rr_scores.items()},
            **{
                method: {str(k): v for k, v in values.items()}
                for method, values in passive.items()
            },
        },
    }


def lexical_distance(left: str, right: str) -> float:
    import re

    a = Counter(re.findall(r"[a-z0-9]+", left.lower()))
    b = Counter(re.findall(r"[a-z0-9]+", right.lower()))
    numerator = sum(a[token] * b[token] for token in set(a) & set(b))
    left_norm = math.sqrt(sum(value * value for value in a.values()))
    right_norm = math.sqrt(sum(value * value for value in b.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    return float(1.0 - numerator / (left_norm * right_norm))


def window_pairs(
    sentences: Sequence[str],
    *,
    window_sentences: int = 3,
) -> list[tuple[str, str]]:
    return [
        (
            " ".join(sentences[max(0, edge + 1 - window_sentences) : edge + 1]),
            " ".join(
                sentences[edge + 1 : min(len(sentences), edge + 1 + window_sentences)]
            ),
        )
        for edge in range(len(sentences) - 1)
    ]


def score_lexical_document(document: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    scores = {
        index: lexical_distance(left, right)
        for index, (left, right) in enumerate(window_pairs(document["sentences"]))
    }
    return {
        "format": "right_reset.wiki50_scores.v1",
        "document_id": document["document_id"],
        "text_sha256": document_text_sha256(document),
        "sentence_count": len(document["sentences"]),
        "runtime_seconds": float(time.perf_counter() - started),
        "scores": {
            "lexical_cohesion": {str(k): v for k, v in scores.items()},
        },
    }


def score_bge_document(model: Any, document: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    pairs = window_pairs(document["sentences"])
    flat = [value for pair in pairs for value in pair]
    embeddings = embed_texts(
        model,
        flat,
        query=False,
        model_name=BGE_MODEL,
        batch_size=32,
    )
    scores = {
        index: float(1.0 - np.dot(embeddings[2 * index], embeddings[2 * index + 1]))
        for index in range(len(pairs))
    }
    return {
        "format": "right_reset.wiki50_scores.v1",
        "document_id": document["document_id"],
        "text_sha256": document_text_sha256(document),
        "sentence_count": len(document["sentences"]),
        "runtime_seconds": float(time.perf_counter() - started),
        "scores": {"bge_boundary": {str(k): v for k, v in scores.items()}},
    }


def score_path(output_dir: Path, scorer: str, split: str, document_id: str) -> Path:
    return output_dir / "scores" / scorer / split / f"{document_id}.json"


def write_score(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, result)


def score_non_qwen(
    *,
    scorer: str,
    corpus_dir: Path,
    output_dir: Path,
    device: str,
) -> None:
    model = load_embedder(BGE_MODEL, BGE_REVISION, device) if scorer == "bge" else None
    for split in ("calibration", "evaluation"):
        corpus = load_corpus(corpus_dir / f"{split}_corpus.json")
        for index, document in enumerate(corpus["documents"], start=1):
            path = score_path(output_dir, scorer, split, document["document_id"])
            if path.exists():
                continue
            result = (
                score_bge_document(model, document)
                if scorer == "bge"
                else score_lexical_document(document)
            )
            write_score(path, result)
            print(f"{scorer} {split} {index}/{len(corpus['documents'])}")
    del model
    clear_memory(str(device))


def score_qwen(
    *,
    corpus_dir: Path,
    output_dir: Path,
    device: str,
    maximum_documents: int | None,
) -> None:
    require_memory_headroom(30, stage="Qwen Wiki-50 model load")
    backend = HFHiddenBackend.load(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        device=device,
        dtype="float16",
        local_files_only=True,
    )
    hook_difference = validate_layer_capture(backend)
    jobs: list[tuple[int, str, dict[str, Any]]] = []
    for split in ("calibration", "evaluation"):
        corpus = load_corpus(corpus_dir / f"{split}_corpus.json")
        for document in corpus["documents"]:
            path = score_path(output_dir, "qwen", split, document["document_id"])
            if path.exists():
                continue
            token_count = int(backend.tokenize(document_text(document)).numel())
            jobs.append((token_count, split, document))
    jobs.sort(key=lambda item: (item[0], item[1], item[2]["document_id"]))
    if maximum_documents is not None:
        jobs = jobs[: int(maximum_documents)]
    atomic_json(
        output_dir / "qwen_run_metadata.json",
        {
            "model": CHUNKER_MODEL,
            "revision": CHUNKER_REVISION,
            "device": str(backend.device),
            "dtype": backend.model_dtype,
            "layer": LAYER,
            "window": WINDOW,
            "skip": SKIP,
            "layer_hook_max_abs_difference": hook_difference,
        },
    )
    with MemoryWatchdog(minimum_percent=15):
        for index, (token_count, split, document) in enumerate(jobs, start=1):
            require_memory_headroom(
                20, stage=f"Wiki-50 document {document['document_id']}"
            )
            result = score_qwen_document(backend, document)
            result["tokens"] = token_count
            path = score_path(output_dir, "qwen", split, document["document_id"])
            write_score(path, result)
            print(
                f"qwen {split} {index}/{len(jobs)} "
                f"id={document['document_id']} tokens={token_count} "
                f"seconds={result['runtime_seconds']:.2f}",
                flush=True,
            )
            gc.collect()
            clear_memory(str(backend.device))
    backend_device = str(backend.device)
    del backend
    clear_memory(backend_device)


def segment_masses(sentence_count: int, boundaries: set[int]) -> list[int]:
    ordered = sorted(int(value) for value in boundaries)
    ends = ordered + [int(sentence_count) - 1]
    starts = [0] + [value + 1 for value in ordered]
    return [end - start + 1 for start, end in zip(starts, ends)]


def metric_parts(
    sentence_count: int,
    predicted: set[int],
    gold: set[int],
) -> dict[str, int]:
    hypothesis_masses = segment_masses(sentence_count, predicted)
    gold_masses = segment_masses(sentence_count, gold)
    pk_false, pk_count = segeval.pk(hypothesis_masses, gold_masses, return_parts=True)
    wd_false, wd_count = segeval.window_diff(
        hypothesis_masses, gold_masses, return_parts=True
    )
    return {
        "pk_false": int(pk_false),
        "pk_count": int(pk_count),
        "wd_false": int(wd_false),
        "wd_count": int(wd_count),
        "tp": len(predicted & gold),
        "predicted_boundaries": len(predicted),
        "gold_boundaries": len(gold),
    }


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    pk_false = sum(int(row["pk_false"]) for row in rows)
    pk_count = sum(int(row["pk_count"]) for row in rows)
    wd_false = sum(int(row["wd_false"]) for row in rows)
    wd_count = sum(int(row["wd_count"]) for row in rows)
    tp = sum(int(row["tp"]) for row in rows)
    predicted = sum(int(row["predicted_boundaries"]) for row in rows)
    gold = sum(int(row["gold_boundaries"]) for row in rows)
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "Pk": pk_false / pk_count if pk_count else 0.0,
        "WindowDiff": wd_false / wd_count if wd_count else 0.0,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "predicted_segments_mean": statistics.fmean(
            int(row["predicted_boundaries"]) + 1 for row in rows
        ),
        "gold_segments_mean": statistics.fmean(
            int(row["gold_boundaries"]) + 1 for row in rows
        ),
        "segment_count_signed_bias": statistics.fmean(
            int(row["predicted_boundaries"]) - int(row["gold_boundaries"])
            for row in rows
        ),
    }


def predictions(scores: dict[int, float], threshold: float) -> set[int]:
    return {int(edge) for edge, value in scores.items() if float(value) >= threshold}


def calibration_threshold(
    documents: Sequence[dict[str, Any]],
    scores: dict[str, dict[int, float]],
) -> dict[str, float]:
    unique = sorted(
        {float(value) for values in scores.values() for value in values.values()},
        reverse=True,
    )
    thresholds = [math.inf] + unique
    best: tuple[tuple[float, float, float], dict[str, float]] | None = None
    for threshold in thresholds:
        rows = []
        for document in documents:
            document_id = str(document["document_id"])
            gold = {int(value) for value in document["internal_boundary_sentences"]}
            predicted = predictions(scores[document_id], threshold)
            rows.append(metric_parts(len(document["sentences"]), predicted, gold))
        metrics = aggregate_rows(rows)
        key = (
            float(metrics["Pk"]),
            -float(metrics["boundary_f1"]),
            -float(threshold),
        )
        if best is None or key < best[0]:
            best = (key, {"threshold": float(threshold), **metrics})
    if best is None:
        raise ValueError("could not calibrate an empty score set")
    return best[1]


def read_method_scores(
    output_dir: Path,
    *,
    split: str,
    documents: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[int, float]]]:
    methods: dict[str, dict[str, dict[int, float]]] = {
        method: {} for method in SCORE_METHODS
    }
    scorer_for_method = {
        "right_reset": "qwen",
        "residual_jump": "qwen",
        "local_hidden_distance": "qwen",
        "bge_boundary": "bge",
        "lexical_cohesion": "lexical",
    }
    for method, scorer in scorer_for_method.items():
        for document in documents:
            document_id = str(document["document_id"])
            path = score_path(output_dir, scorer, split, document_id)
            if not path.exists():
                raise FileNotFoundError(path)
            with path.open() as stream:
                result = json.load(stream)
            if result["text_sha256"] != document_text_sha256(document):
                raise ValueError(f"score input hash mismatch for {document_id}")
            raw_scores = result["scores"][method]
            expected = set(range(len(document["sentences"]) - 1))
            parsed = {int(edge): float(value) for edge, value in raw_scores.items()}
            if set(parsed) != expected or not all(
                math.isfinite(value) for value in parsed.values()
            ):
                raise ValueError(f"incomplete {method} scores for {document_id}")
            methods[method][document_id] = parsed
    return methods


def uniform_predictions(sentence_count: int, mean_length: float) -> set[int]:
    output: set[int] = set()
    cursor = float(mean_length)
    while round(cursor) < sentence_count:
        edge = max(0, min(sentence_count - 2, round(cursor) - 1))
        output.add(edge)
        cursor += float(mean_length)
    return output


def average_precision(scores: dict[int, float], gold: set[int]) -> float:
    if not gold:
        return float("nan")
    ordered = sorted(scores, key=lambda edge: (-scores[edge], edge))
    hits = 0
    total = 0.0
    for rank, edge in enumerate(ordered, start=1):
        if edge in gold:
            hits += 1
            total += hits / rank
    return total / len(gold)


def quantile_interval(values: Sequence[float]) -> list[float]:
    return [
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    ]


def evaluate(
    *,
    corpus_dir: Path,
    output_dir: Path,
) -> None:
    calibration_docs = load_corpus(corpus_dir / "calibration_corpus.json")["documents"]
    evaluation_docs = load_corpus(corpus_dir / "evaluation_corpus.json")["documents"]
    calibration_scores = read_method_scores(
        output_dir, split="calibration", documents=calibration_docs
    )
    evaluation_scores = read_method_scores(
        output_dir, split="evaluation", documents=evaluation_docs
    )
    calibration: dict[str, dict[str, float]] = {}
    for method in SCORE_METHODS:
        calibration[method] = calibration_threshold(
            calibration_docs, calibration_scores[method]
        )
    mean_length = statistics.fmean(
        length
        for document in calibration_docs
        for length in document["segment_sentence_lengths"]
    )
    all_rows: dict[str, list[dict[str, Any]]] = {
        method: [] for method in (*SCORE_METHODS, "uniform_length")
    }
    for document in evaluation_docs:
        document_id = str(document["document_id"])
        gold = {int(value) for value in document["internal_boundary_sentences"]}
        for method in SCORE_METHODS:
            score_values = evaluation_scores[method][document_id]
            predicted = predictions(score_values, calibration[method]["threshold"])
            ap = average_precision(score_values, gold)
            row = {
                "document_id": document_id,
                **metric_parts(len(document["sentences"]), predicted, gold),
                "average_precision": ap if math.isfinite(ap) else None,
            }
            all_rows[method].append(row)
        uniform = uniform_predictions(len(document["sentences"]), mean_length)
        all_rows["uniform_length"].append(
            {
                "document_id": document_id,
                **metric_parts(len(document["sentences"]), uniform, gold),
                "average_precision": None,
            }
        )

    rng = np.random.default_rng(SEED)
    selections = rng.integers(
        0, len(evaluation_docs), size=(BOOTSTRAP_SAMPLES, len(evaluation_docs))
    )
    summary: dict[str, dict[str, Any]] = {}
    bootstrap_pk: dict[str, list[float]] = {}
    for method, rows in all_rows.items():
        metrics = aggregate_rows(rows)
        values = [
            aggregate_rows([rows[int(index)] for index in selection])["Pk"]
            for selection in selections
        ]
        bootstrap_pk[method] = values
        finite_ap = [
            float(row["average_precision"])
            for row in rows
            if row["average_precision"] is not None
            and math.isfinite(float(row["average_precision"]))
        ]
        summary[method] = {
            **metrics,
            "Pk_interval": quantile_interval(values),
            "mean_average_precision": (
                statistics.fmean(finite_ap) if finite_ap else None
            ),
        }
    pairwise = {}
    for method in summary:
        if method == "right_reset":
            continue
        differences = [
            rr - other
            for rr, other in zip(bootstrap_pk["right_reset"], bootstrap_pk[method])
        ]
        pairwise[f"right_reset_minus_{method}"] = {
            "Pk_difference": summary["right_reset"]["Pk"] - summary[method]["Pk"],
            "interval": quantile_interval(differences),
        }
    public_calibration = {}
    for method, values in calibration.items():
        threshold = float(values["threshold"])
        public_calibration[method] = {
            **values,
            "threshold": threshold if math.isfinite(threshold) else None,
            "selection_rule": (
                "score >= threshold" if math.isfinite(threshold) else "no boundaries"
            ),
        }
    result = {
        "format": "right_reset.wiki50_evaluation.v1",
        "protocol_sha256": hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
        "calibration": public_calibration,
        "uniform_mean_section_length": mean_length,
        "summary": summary,
        "right_reset_pairwise": pairwise,
        "published_reference_Pk": {
            "Koshorek_supervised_model": 0.1824,
            "GraphSeg": 0.6356,
            "random": 0.5265,
            "human": 0.1497,
        },
        "bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": SEED,
            "unit": "document",
        },
        "rows": all_rows,
    }
    atomic_json(output_dir / "evaluation.json", result)
    print(json.dumps({"summary": summary, "pairwise": pairwise}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("lexical", "bge", "qwen", "evaluate"))
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--maximum-documents", type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "qwen":
        score_qwen(
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            device=args.device,
            maximum_documents=args.maximum_documents,
        )
    elif args.command in {"bge", "lexical"}:
        score_non_qwen(
            scorer=args.command,
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            device=resolved_device(args.device),
        )
    else:
        evaluate(corpus_dir=args.corpus_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
