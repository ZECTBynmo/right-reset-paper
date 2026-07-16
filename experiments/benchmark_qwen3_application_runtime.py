"""Time the deployed Qwen3-4B Right Reset application scorer."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import time
from typing import Any

import torch

from experiments.run_hidden_record_boundary import stream_candidate_edges
from experiments.run_ocr_curation_benchmark import load_ocr_streams
from experiments.run_open_record_benchmark import open_segments
from experiments.run_qasper_retrieval import CHUNKER_MODEL, CHUNKER_REVISION, encode_offsets, resolved_device
from right_reset_atomizer.hidden import HFHiddenBackend
from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


PROTOCOL_PATH = Path("experiments/qwen3_application_runtime_protocol_v1.json")
LAYER = 27
WINDOW = 24


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory_snapshot(device: str) -> dict[str, int | None]:
    driver = None
    current = None
    if device == "mps":
        driver = int(torch.mps.driver_allocated_memory())
        current = int(torch.mps.current_allocated_memory())
    elif device == "cuda":
        driver = int(torch.cuda.memory_reserved())
        current = int(torch.cuda.memory_allocated())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() != "Darwin":
        rss *= 1024
    return {"driver_bytes": driver, "current_bytes": current, "process_max_rss_bytes": rss}


@torch.no_grad()
def full_hidden_states(backend: HFHiddenBackend, ids: torch.Tensor) -> torch.Tensor:
    output = backend.hidden_model(
        input_ids=ids.to(backend.device).unsqueeze(0),
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = output.hidden_states[LAYER][0].detach().cpu().float()
    del output
    return hidden


@torch.no_grad()
def time_stream(
    stream: Any,
    backend: HFHiddenBackend,
    *,
    device: str,
    cut_penalty: float,
) -> dict[str, Any]:
    synchronize(device)
    start = time.perf_counter()
    ids, offsets = encode_offsets(backend.tokenizer, stream.text)
    edges, _, _ = stream_candidate_edges(stream.text, offsets, window=WINDOW)
    tokenization_seconds = time.perf_counter() - start

    synchronize(device)
    start = time.perf_counter()
    full_hidden = full_hidden_states(backend, ids)
    synchronize(device)
    full_seconds = time.perf_counter() - start

    eligible_set = set(edges)
    eligible = tuple(edge in eligible_set for edge in range(int(ids.numel()) - 1))
    synchronize(device)
    start = time.perf_counter()
    values = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden,
        config=RightResetConfig(
            layer=LAYER,
            reset_window_tokens=WINDOW,
            reset_skip_first=1,
            reset_batch_size=8,
            require_full_window=True,
            position_mode="preserve",
        ),
        eligible_boundaries=eligible,
    ).strength
    synchronize(device)
    reset_seconds = time.perf_counter() - start
    scores = {edge: float(values[edge]) for edge in edges if values[edge] is not None}
    if len(scores) != len(edges):
        raise ValueError(f"missing RR scores for {stream.stream_id}")
    token_count = int(ids.numel())

    start = time.perf_counter()
    spans = open_segments(
        scores,
        token_count=token_count,
        cut_penalty=float(cut_penalty),
    )
    dynamic_program_seconds = time.perf_counter() - start
    memory = memory_snapshot(device)
    del ids, offsets, full_hidden, values, scores, eligible
    return {
        "domain": stream.domain,
        "stream_id": stream.stream_id,
        "tokens": token_count,
        "candidates": len(edges),
        "predicted_chunks": len(spans),
        "tokenization_and_candidates_seconds": tokenization_seconds,
        "full_context_hidden_states_seconds": full_seconds,
        "reset_scoring_seconds": reset_seconds,
        "dynamic_program_seconds": dynamic_program_seconds,
        "warm_scorer_seconds": tokenization_seconds + full_seconds + reset_seconds + dynamic_program_seconds,
        "memory": memory,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-path", type=Path, default=PROTOCOL_PATH)
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=Path("results/ocr_curation_corpora/evaluation_primary.json"),
    )
    parser.add_argument(
        "--warmup-corpus-path",
        type=Path,
        default=Path("results/ocr_curation_corpora/calibration_primary.json"),
    )
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=Path("results/ocr_curation_extension_v1_calibration_primary/calibration.json"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/qwen3_application_runtime_v1/results.json"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_path.exists():
        raise FileExistsError(args.output_path)
    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    corpus, streams = load_ocr_streams(args.corpus_path)
    _, warmup_streams = load_ocr_streams(args.warmup_corpus_path)
    if str(corpus["condition"]) != "primary_180dpi" or len(streams) != 60:
        raise ValueError("runtime protocol requires all 60 primary OCR evaluation streams")
    calibration = json.loads(args.calibration_path.read_text(encoding="utf-8"))
    cut_penalty = float(calibration["penalties"]["right_reset"])
    device = resolved_device(args.device)

    synchronize(device)
    load_start = time.perf_counter()
    backend = HFHiddenBackend.load(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        device=device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    synchronize(device)
    model_load_seconds = time.perf_counter() - load_start

    print(f"[warmup] {warmup_streams[0].stream_id}", flush=True)
    _ = time_stream(warmup_streams[0], backend, device=device, cut_penalty=cut_penalty)
    gc.collect()

    rows = []
    wall_start = time.perf_counter()
    for index, stream in enumerate(streams, start=1):
        row = time_stream(stream, backend, device=device, cut_penalty=cut_penalty)
        rows.append(row)
        print(
            f"[score {index:02d}/{len(streams)}] {stream.stream_id}: "
            f"{row['tokens']} tokens, {row['candidates']} candidates, "
            f"{row['warm_scorer_seconds']:.3f}s",
            flush=True,
        )
    synchronize(device)
    workload_wall_seconds = time.perf_counter() - wall_start
    total_tokens = sum(int(row["tokens"]) for row in rows)
    total_candidates = sum(int(row["candidates"]) for row in rows)
    measured_seconds = sum(float(row["warm_scorer_seconds"]) for row in rows)
    max_driver = max(
        (int(row["memory"]["driver_bytes"]) for row in rows if row["memory"]["driver_bytes"] is not None),
        default=None,
    )
    max_rss = max(int(row["memory"]["process_max_rss_bytes"]) for row in rows)
    payload = {
        "protocol": protocol,
        "protocol_sha256": sha256_file(args.protocol_path),
        "inputs": {
            "corpus_sha256": sha256_file(args.corpus_path),
            "warmup_corpus_sha256": sha256_file(args.warmup_corpus_path),
            "calibration_sha256": sha256_file(args.calibration_path),
            "cut_penalty": cut_penalty,
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
            "dtype": args.dtype,
        },
        "summary": {
            "streams": len(rows),
            "source_tokens": total_tokens,
            "candidates": total_candidates,
            "candidate_density_per_source_token": total_candidates / total_tokens,
            "model_load_seconds": model_load_seconds,
            "measured_warm_scorer_seconds": measured_seconds,
            "workload_wall_seconds": workload_wall_seconds,
            "source_tokens_per_second": total_tokens / measured_seconds,
            "candidates_per_second": total_candidates / measured_seconds,
            "seconds_per_million_source_tokens": measured_seconds * 1_000_000 / total_tokens,
            "median_stream_seconds": statistics.median(
                float(row["warm_scorer_seconds"]) for row in rows
            ),
            "p10_stream_seconds": statistics.quantiles(
                [float(row["warm_scorer_seconds"]) for row in rows], n=10
            )[0],
            "p90_stream_seconds": statistics.quantiles(
                [float(row["warm_scorer_seconds"]) for row in rows], n=10
            )[-1],
            "phase_seconds": {
                key: sum(float(row[key]) for row in rows)
                for key in (
                    "tokenization_and_candidates_seconds",
                    "full_context_hidden_states_seconds",
                    "reset_scoring_seconds",
                    "dynamic_program_seconds",
                )
            },
            "max_observed_driver_bytes": max_driver,
            "process_max_rss_bytes": max_rss,
        },
        "streams": rows,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_path.with_suffix(args.output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output_path)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
