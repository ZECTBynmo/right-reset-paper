"""Memory-safe prompted-LLM baseline for flattened-record recovery."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import AbstractContextManager
import gc
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from transformers import AutoTokenizer

from experiments.application_utils import stream_candidate_edges
from experiments.model_utils import (
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    encode_offsets,
    sha256_file,
)
from experiments.run_ocr_curation_benchmark import atomic_json, load_ocr_streams
from experiments.run_ocr_curation_extension import (
    CURATION_METRICS,
    PRIMARY_METRICS,
    curation_metrics,
    quantile_interval,
    stratified_selections,
)
from experiments.run_open_record_benchmark import PENALTY_GRID, open_segments


PROTOCOL_PATH = Path("experiments/prompted_segmenter_protocol_v7.json")
MODEL_NAME = "Qwen/Qwen3-4B-MLX-4bit"
MODEL_REVISION = "52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495"
MAX_NEW_TOKENS = 256
ENABLE_THINKING = False
MLX_MEMORY_LIMIT_BYTES = 6 * 1024**3
MLX_CACHE_LIMIT_BYTES = 128 * 1024**2
PRELOAD_FREE_PERCENT = 30
PRESTREAM_FREE_PERCENT = 22
WATCHDOG_FREE_PERCENT = 15
WINDOW = 24
BATCH_SIZE = 12
LEFT_CONTEXT_TOKENS = 96
RIGHT_CONTEXT_TOKENS = 96

SYSTEM_PROMPT = (
    "You score possible joins between independent source records in flattened text. "
    "Respond with one valid JSON object and no other text."
)
USER_TEMPLATE = """This window comes from text formed by concatenating independent source records with one ordinary space and deleting the boundaries.
Adjacent records were deliberately selected to be topically similar, so topic change alone is weak evidence. Internal sentence boundaries are usually not record boundaries. Records are normally 48 to 384 tokens long. The window may begin or end inside a record.

Tags mark candidate positions and are not part of the text. For every candidate ID listed below, estimate the probability from 0 to 1 that a new independent source record begins immediately after that tag. Most candidates are not record boundaries.

Candidate IDs: {candidate_ids}

Return a JSON object with exactly one key named scores. Its value must map every listed candidate ID to one numeric probability. Do not return explanations or omit IDs.

TEXT:
{text}"""


def system_free_percentage() -> int:
    completed = subprocess.run(
        ["/usr/bin/memory_pressure", "-Q"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", completed.stdout)
    if match is None:
        raise RuntimeError("could not parse memory_pressure -Q")
    return int(match.group(1))


def process_rss_bytes(pid: int | None = None) -> int:
    completed = subprocess.run(
        ["/bin/ps", "-o", "rss=", "-p", str(pid or os.getpid())],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return int(completed.stdout.strip()) * 1024


def require_memory_headroom(minimum_percent: int, *, stage: str) -> int:
    free = system_free_percentage()
    if free < int(minimum_percent):
        raise RuntimeError(
            f"refusing {stage}: system memory free is {free}%, below {minimum_percent}%"
        )
    return free


class MemoryWatchdog(AbstractContextManager["MemoryWatchdog"]):
    """Terminate the worker before sustained system-wide critical pressure."""

    def __init__(
        self,
        *,
        minimum_percent: int,
        interval_seconds: float = 2.0,
        free_percentage: Callable[[], int] = system_free_percentage,
    ) -> None:
        self.minimum_percent = int(minimum_percent)
        self.interval_seconds = float(interval_seconds)
        self.free_percentage = free_percentage
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        consecutive = 0
        while not self._stop.wait(self.interval_seconds):
            try:
                free = self.free_percentage()
            except Exception:
                continue
            consecutive = consecutive + 1 if free < self.minimum_percent else 0
            if consecutive >= 2:
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def __enter__(self) -> "MemoryWatchdog":
        self._thread = threading.Thread(
            target=self._run, name="memory-pressure-watchdog", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 1.0)


def candidate_marker(index: int) -> str:
    return f"C{int(index):03d}"


def marked_candidate_text(
    text: str,
    offsets: Sequence[Sequence[int]],
    edges: Sequence[int],
) -> tuple[str, dict[str, int]]:
    mapping = {candidate_marker(index): int(edge) for index, edge in enumerate(edges, start=1)}
    insertions = [
        (int(offsets[int(edge) + 1][0]), f"⟦{marker}⟧")
        for marker, edge in mapping.items()
    ]
    marked = str(text)
    for position, marker in reversed(insertions):
        marked = marked[:position] + marker + marked[position:]
    return marked, mapping


def build_scoring_chat(text: str, candidate_ids: Sequence[str]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                text=text,
                candidate_ids=", ".join(candidate_ids),
            ),
        },
    ]


def extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def marked_candidate_window(
    text: str,
    offsets: Sequence[Sequence[int]],
    edges: Sequence[int],
    *,
    marker_offset: int,
    left_context: int = LEFT_CONTEXT_TOKENS,
    right_context: int = RIGHT_CONTEXT_TOKENS,
) -> tuple[str, dict[str, int]]:
    first = int(edges[0])
    last = int(edges[-1])
    token_start = max(0, first + 1 - int(left_context))
    token_end = min(len(offsets), last + 1 + int(right_context))
    char_start = int(offsets[token_start][0])
    char_end = int(offsets[token_end - 1][1])
    mapping = {
        candidate_marker(marker_offset + index): int(edge)
        for index, edge in enumerate(edges, start=1)
    }
    insertions = [
        (
            int(offsets[edge + 1][0]) - char_start,
            f"⟦{marker}⟧",
        )
        for marker, edge in mapping.items()
    ]
    marked = text[char_start:char_end]
    for position, marker in reversed(insertions):
        marked = marked[:position] + marker + marked[position:]
    return marked, mapping


def parse_score_response(
    text: str, mapping: dict[str, int]
) -> tuple[dict[int, float], dict[str, Any]]:
    payload = extract_json_object(text)
    scores = {int(edge): -1.0 for edge in mapping.values()}
    diagnostics: dict[str, Any] = {
        "parse_success": False,
        "reported_scores": 0,
        "accepted_scores": 0,
        "invalid_entries": 0,
    }
    if payload is None or not isinstance(payload.get("scores"), dict):
        return scores, diagnostics
    diagnostics["parse_success"] = True
    reported = payload["scores"]
    diagnostics["reported_scores"] = len(reported)
    accepted: dict[int, float] = {}
    for marker, value in reported.items():
        normalized = str(marker).upper()
        try:
            probability = float(value)
        except (TypeError, ValueError):
            diagnostics["invalid_entries"] += 1
            continue
        if normalized not in mapping or not math.isfinite(probability):
            diagnostics["invalid_entries"] += 1
            continue
        accepted[int(mapping[normalized])] = min(1.0, max(0.0, probability))
    scores.update(accepted)
    diagnostics["accepted_scores"] = len(accepted)
    diagnostics["missing_scores"] = len(mapping) - len(accepted)
    return scores, diagnostics


def prompt_batches_for_stream(
    stream: Any,
    existing: dict[str, Any],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    ids, offsets = encode_offsets(tokenizer, stream.text)
    edges, _, _ = stream_candidate_edges(stream.text, offsets, window=WINDOW)
    expected = sorted(int(edge) for edge in existing["scores"]["right_reset"])
    if int(ids.numel()) != int(existing["tokens"]) or edges != expected:
        raise ValueError(f"candidate alignment changed for {stream.stream_id}")
    batches = []
    for batch_index, start in enumerate(range(0, len(edges), BATCH_SIZE)):
        local_edges = edges[start : start + BATCH_SIZE]
        marked, mapping = marked_candidate_window(
            stream.text,
            offsets,
            local_edges,
            marker_offset=start,
        )
        batches.append(
            {
                "batch_index": batch_index,
                "mapping": mapping,
                "chat": build_scoring_chat(marked, list(mapping)),
            }
        )
    return batches


def prompt_spans(
    existing: dict[str, Any], scores: dict[int, float], penalty: float
) -> list[tuple[int, int]]:
    return open_segments(
        scores,
        token_count=int(existing["tokens"]),
        cut_penalty=float(penalty),
    )


def calibration_objective(
    existing_results: dict[str, dict[str, Any]],
    prompted_scores: dict[str, dict[int, float]],
    penalty: float,
) -> dict[str, float]:
    metrics = [
        curation_metrics(
            existing_results[stream_id],
            prompt_spans(
                existing_results[stream_id], prompted_scores[stream_id], penalty
            ),
        )
        for stream_id in sorted(prompted_scores)
    ]
    return {
        "clean_unit_yield_90": statistics.fmean(
            value["clean_unit_yield_90"] for value in metrics
        ),
        "partition_f1": statistics.fmean(value["partition_f1"] for value in metrics),
        "count_mae": statistics.fmean(value["count_mae"] for value in metrics),
    }


def calibrate_penalty(
    existing_results: dict[str, dict[str, Any]],
    prompted_scores: dict[str, dict[int, float]],
) -> tuple[float, list[dict[str, float]]]:
    curve = []
    candidates = []
    for penalty in PENALTY_GRID:
        values = calibration_objective(existing_results, prompted_scores, float(penalty))
        row = {"penalty": float(penalty), **values}
        curve.append(row)
        candidates.append(
            (
                values["clean_unit_yield_90"],
                values["partition_f1"],
                -values["count_mae"],
                float(penalty),
            )
        )
    return max(candidates)[3], curve


def paired_summary(
    rows: Sequence[dict[str, Any]],
    existing_results: dict[str, dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    indexed: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in sorted(rows, key=lambda value: (str(value["domain"]), str(value["stream_id"]))):
        indexed[str(row["domain"])][str(row["stream_id"])] = {
            key: float(value)
            for key, value in row.items()
            if key not in {"domain", "stream_id"}
        }
    summary = []
    pairwise: dict[str, Any] = {}
    all_ids = [
        (domain, stream_id)
        for domain in sorted(indexed)
        for stream_id in sorted(indexed[domain])
    ]
    rr_metrics = {
        stream_id: existing_results[stream_id]["methods"]["right_reset"]["metrics"]
        for _, stream_id in all_ids
    }
    for metric_index, metric in enumerate(CURATION_METRICS):
        selections = stratified_selections(indexed, samples=samples, seed=seed + metric_index)

        def llm_mean(selection: Sequence[tuple[str, str]]) -> float:
            return statistics.fmean(indexed[d][s][metric] for d, s in selection)

        point = llm_mean(all_ids)
        low, high = quantile_interval([llm_mean(selection) for selection in selections])
        summary.append(
            {
                "method": "prompted_qwen3_4b",
                "metric": metric,
                "mean": point,
                "ci_low": low,
                "ci_high": high,
                "streams": len(all_ids),
            }
        )
        if metric not in PRIMARY_METRICS:
            continue

        def difference(selection: Sequence[tuple[str, str]]) -> float:
            return statistics.fmean(
                float(rr_metrics[stream_id][metric]) - indexed[domain][stream_id][metric]
                for domain, stream_id in selection
            )

        differences = [difference(selection) for selection in selections]
        delta_low, delta_high = quantile_interval(differences)
        pairwise[metric] = {
            "right_reset_minus_prompted_qwen3_4b": {
                "delta": difference(all_ids),
                "ci_low": delta_low,
                "ci_high": delta_high,
            }
        }
    return summary, pairwise


def load_inputs(
    corpus_path: Path, existing_path: Path
) -> tuple[list[Any], dict[str, dict[str, Any]]]:
    _, streams = load_ocr_streams(corpus_path)
    existing = json.loads(existing_path.read_text(encoding="utf-8"))
    if set(existing) != {stream.stream_id for stream in streams}:
        raise ValueError("corpus and existing-result stream IDs differ")
    return streams, existing


def load_raw_outputs(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def configure_mlx_memory() -> Any:
    import mlx.core as mx

    mx.set_memory_limit(MLX_MEMORY_LIMIT_BYTES)
    mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
    return mx


def load_generator(*, local_files_only: bool) -> tuple[Any, Any, Any]:
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    local_path = snapshot_download(
        MODEL_NAME,
        revision=MODEL_REVISION,
        local_files_only=local_files_only,
    )
    model, tokenizer = load(local_path)
    sampler = make_sampler(temp=0.0)

    def run(chat: list[dict[str, str]]) -> tuple[str, int]:
        prompt = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )
        prompt_tokens = len(tokenizer.encode(prompt))
        text = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=MAX_NEW_TOKENS,
            sampler=sampler,
            verbose=False,
        )
        return str(text).strip(), prompt_tokens

    return run, model, tokenizer


def generate_outputs(
    streams: Sequence[Any],
    existing: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    local_files_only: bool,
    max_streams: int | None,
) -> dict[str, Any]:
    base_tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        local_files_only=local_files_only,
    )
    raw = load_raw_outputs(output_path)
    pending = [
        stream
        for stream in streams
        if not bool(raw.get(stream.stream_id, {}).get("complete", False))
    ]
    if max_streams is not None:
        pending = pending[: int(max_streams)]
    if not pending:
        return raw

    require_memory_headroom(PRELOAD_FREE_PERCENT, stage="model loading")
    mx = configure_mlx_memory()
    generator, model, llm_tokenizer = load_generator(local_files_only=local_files_only)
    del model
    require_memory_headroom(PRESTREAM_FREE_PERCENT, stage="first generation")
    with MemoryWatchdog(minimum_percent=WATCHDOG_FREE_PERCENT):
        for index, stream in enumerate(pending, start=1):
            batches = prompt_batches_for_stream(
                stream, existing[stream.stream_id], base_tokenizer
            )
            row = raw.setdefault(
                stream.stream_id,
                {
                    "stream_id": stream.stream_id,
                    "domain": stream.domain,
                    "batches": {},
                    "complete": False,
                },
            )
            stored_batches = row.setdefault("batches", {})
            for batch in batches:
                batch_key = str(batch["batch_index"])
                if batch_key in stored_batches:
                    continue
                free_before = require_memory_headroom(
                    PRESTREAM_FREE_PERCENT,
                    stage=f"generation for {stream.stream_id} batch {batch_key}",
                )
                started = time.perf_counter()
                response, prompt_tokens = generator(batch["chat"])
                elapsed = time.perf_counter() - started
                scores, diagnostics = parse_score_response(
                    response, batch["mapping"]
                )
                stored_batches[batch_key] = {
                    "raw_response": response,
                    "scores": {str(edge): value for edge, value in scores.items()},
                    "diagnostics": diagnostics,
                    "prompt_tokens": prompt_tokens,
                    "elapsed_seconds": elapsed,
                    "memory": {
                        "free_percent_before": free_before,
                        "free_percent_after": system_free_percentage(),
                        "rss_bytes": process_rss_bytes(),
                        "mlx_active_bytes": int(mx.get_active_memory()),
                        "mlx_cache_bytes": int(mx.get_cache_memory()),
                        "mlx_peak_bytes": int(mx.get_peak_memory()),
                    },
                }
                atomic_json(output_path, raw)
                mx.clear_cache()
                gc.collect()
            ordered = [stored_batches[str(i)] for i in range(len(batches))]
            combined_scores = {
                edge: value
                for batch_row in ordered
                for edge, value in batch_row["scores"].items()
            }
            parse_rate = statistics.fmean(
                float(batch_row["diagnostics"]["parse_success"])
                for batch_row in ordered
            )
            row.update(
                {
                    "scores": combined_scores,
                    "diagnostics": {
                        "parse_success": bool(parse_rate == 1.0),
                        "batch_parse_success_rate": parse_rate,
                        "accepted_scores": sum(
                            int(batch_row["diagnostics"]["accepted_scores"])
                            for batch_row in ordered
                        ),
                        "missing_scores": sum(
                            int(batch_row["diagnostics"].get("missing_scores", 0))
                            for batch_row in ordered
                        ),
                        "invalid_entries": sum(
                            int(batch_row["diagnostics"]["invalid_entries"])
                            for batch_row in ordered
                        ),
                    },
                    "prompt_tokens": sum(
                        int(batch_row["prompt_tokens"]) for batch_row in ordered
                    ),
                    "elapsed_seconds": sum(
                        float(batch_row["elapsed_seconds"]) for batch_row in ordered
                    ),
                    "memory": {
                        "free_percent_before": max(
                            int(batch_row["memory"]["free_percent_before"])
                            for batch_row in ordered
                        ),
                        "free_percent_after": min(
                            int(batch_row["memory"]["free_percent_after"])
                            for batch_row in ordered
                        ),
                        "rss_bytes": max(
                            int(batch_row["memory"]["rss_bytes"])
                            for batch_row in ordered
                        ),
                        "mlx_active_bytes": max(
                            int(batch_row["memory"]["mlx_active_bytes"])
                            for batch_row in ordered
                        ),
                        "mlx_cache_bytes": max(
                            int(batch_row["memory"]["mlx_cache_bytes"])
                            for batch_row in ordered
                        ),
                        "mlx_peak_bytes": max(
                            int(batch_row["memory"]["mlx_peak_bytes"])
                            for batch_row in ordered
                        ),
                    },
                    "complete": True,
                }
            )
            atomic_json(output_path, raw)
            print(
                f"[{index}/{len(pending)}] {stream.stream_id}: "
                f"batches={len(batches)} "
                f"parse_rate={parse_rate:.3f} "
                f"free={row['memory']['free_percent_after']}%",
                flush=True,
            )
    del generator, llm_tokenizer
    mx.clear_cache()
    gc.collect()
    return raw


def prompted_scores(raw: dict[str, Any]) -> dict[str, dict[int, float]]:
    return {
        stream_id: {int(edge): float(value) for edge, value in row["scores"].items()}
        for stream_id, row in raw.items()
    }


def write_calibration(
    output_dir: Path,
    raw: dict[str, Any],
    existing: dict[str, dict[str, Any]],
) -> float:
    scores = prompted_scores(raw)
    if set(scores) != set(existing):
        raise ValueError("calibration is incomplete")
    penalty, curve = calibrate_penalty(existing, scores)
    atomic_json(
        output_dir / "calibration.json",
        {
            "method": "prompted_qwen3_4b",
            "penalty": penalty,
            "streams": len(scores),
            "parse_success_rate": statistics.fmean(
                float(row["diagnostics"]["parse_success"]) for row in raw.values()
            ),
            "curve": curve,
        },
    )
    return penalty


def write_evaluation(
    output_dir: Path,
    raw: dict[str, Any],
    existing: dict[str, dict[str, Any]],
    *,
    penalty: float,
    samples: int,
    seed: int,
) -> None:
    scores = prompted_scores(raw)
    if set(scores) != set(existing):
        raise ValueError("evaluation is incomplete")
    rows = []
    stream_results = {}
    for stream_id in sorted(scores):
        local_scores = scores[stream_id]
        spans = prompt_spans(existing[stream_id], local_scores, penalty)
        metrics = curation_metrics(existing[stream_id], spans)
        row = {
            "domain": existing[stream_id]["domain"],
            "stream_id": stream_id,
            **metrics,
        }
        rows.append(row)
        stream_results[stream_id] = {
            "domain": row["domain"],
            "spans": [list(span) for span in spans],
            "selected_edges": [int(end) - 1 for _, end in spans[:-1]],
            "metrics": metrics,
            "diagnostics": raw[stream_id]["diagnostics"],
        }
    summary, pairwise = paired_summary(
        rows, existing, samples=samples, seed=seed
    )
    domain_summary = {}
    for domain_index, domain in enumerate(sorted({str(row["domain"]) for row in rows})):
        local_rows = [row for row in rows if str(row["domain"]) == domain]
        local_summary, local_pairwise = paired_summary(
            local_rows,
            existing,
            samples=samples,
            seed=seed + 10_000 + domain_index * 100,
        )
        domain_summary[domain] = {
            "summary": local_summary,
            "pairwise": local_pairwise,
        }
    atomic_json(output_dir / "stream_results.json", stream_results)
    atomic_json(output_dir / "summary.json", summary)
    atomic_json(output_dir / "pairwise.json", pairwise)
    atomic_json(output_dir / "domain_summary.json", domain_summary)
    atomic_json(
        output_dir / "run_summary.json",
        {
            "method": "prompted_qwen3_4b",
            "penalty": float(penalty),
            "streams": len(rows),
            "parse_success_rate": statistics.fmean(
                float(value["diagnostics"]["parse_success"]) for value in raw.values()
            ),
            "mean_elapsed_seconds": statistics.fmean(
                float(value["elapsed_seconds"]) for value in raw.values()
            ),
            "max_rss_bytes": max(
                int(value["memory"]["rss_bytes"]) for value in raw.values()
            ),
            "minimum_system_free_percent": min(
                int(value["memory"]["free_percent_after"]) for value in raw.values()
            ),
            "protocol_sha256": sha256_file(PROTOCOL_PATH),
        },
    )


def dry_run_validate(
    streams: Sequence[Any],
    existing: dict[str, dict[str, Any]],
    *,
    local_files_only: bool,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        local_files_only=local_files_only,
    )
    lengths = []
    batch_counts = []
    for stream in streams:
        batches = prompt_batches_for_stream(
            stream, existing[stream.stream_id], tokenizer
        )
        batch_counts.append(len(batches))
        lengths.extend(len(batch["chat"][1]["content"]) for batch in batches)
        if not batches:
            raise ValueError(f"no candidates for {stream.stream_id}")
    print(
        json.dumps(
            {
                "streams": len(streams),
                "batches": sum(batch_counts),
                "minimum_batches_per_stream": min(batch_counts),
                "maximum_batches_per_stream": max(batch_counts),
                "minimum_prompt_characters": min(lengths),
                "maximum_prompt_characters": max(lengths),
                "model_loaded": False,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--existing-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--max-streams", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    streams, existing = load_inputs(args.corpus, args.existing_results)
    if args.dry_run:
        dry_run_validate(streams, existing, local_files_only=args.local_files_only)
        return
    raw = generate_outputs(
        streams,
        existing,
        args.output_dir / "raw_responses.json",
        local_files_only=args.local_files_only,
        max_streams=args.max_streams,
    )
    complete = sum(bool(value.get("complete", False)) for value in raw.values())
    if args.max_streams is not None and complete < len(streams):
        print(f"checkpointed {complete}/{len(streams)} streams")
        return
    if args.phase == "calibration":
        penalty = write_calibration(args.output_dir, raw, existing)
        print(f"calibrated penalty: {penalty:.3f}")
        return
    if args.calibration is None:
        raise ValueError("--calibration is required for evaluation")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    write_evaluation(
        args.output_dir,
        raw,
        existing,
        penalty=float(calibration["penalty"]),
        samples=args.bootstrap_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
