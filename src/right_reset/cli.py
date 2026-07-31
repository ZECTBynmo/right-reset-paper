from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import transformers

from .hidden import HFHiddenBackend
from .right_reset import RightResetConfig, right_reset_boundary_strengths
from .segment import calibrate_boundary_strengths, segment_tokens


def _read_text(args: argparse.Namespace) -> str:
    if args.text is not None and args.input_file is not None:
        raise ValueError("provide either --text or --input-file, not both")
    if args.text is not None:
        return str(args.text)
    if args.input_file is None:
        raise ValueError("provide --text or --input-file")
    return Path(args.input_file).read_text(encoding=str(args.encoding))


def _preview(
    backend: HFHiddenBackend, ids: torch.Tensor, start: int, end: int, limit: int
) -> str:
    if int(limit) <= 0:
        return ""
    text = backend.decode(ids[int(start) : int(end)])
    normalized = text.replace("\n", "\\n")
    return (
        normalized
        if len(normalized) <= int(limit)
        else normalized[: max(0, int(limit) - 3)] + "..."
    )


def chunk_text(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    config = RightResetConfig(
        layer=int(args.layer),
        final_norm_hook=bool(args.final_norm_hook),
        reset_window_tokens=int(args.reset_window_tokens),
        reset_skip_first=int(args.reset_skip_first),
        reset_batch_size=int(args.reset_batch_size),
        require_full_window=bool(args.require_full_window),
        position_mode=str(args.reset_position_mode),
    )
    config.validate()
    if int(args.max_input_tokens) < 0:
        raise ValueError("max_input_tokens must be non-negative")
    if int(args.preview_chars) < 0:
        raise ValueError("preview_chars must be non-negative")
    if int(args.min_tokens) < 1:
        raise ValueError("min_tokens must be at least 1")
    if int(args.max_tokens_per_chunk) < int(args.min_tokens):
        raise ValueError("max_tokens_per_chunk must be at least min_tokens")
    if not (
        int(args.min_tokens)
        <= int(args.target_tokens)
        <= int(args.max_tokens_per_chunk)
    ):
        raise ValueError(
            "target_tokens must be between min_tokens and max_tokens_per_chunk"
        )
    if (
        not math.isfinite(float(args.segment_penalty))
        or float(args.segment_penalty) < 0.0
    ):
        raise ValueError("segment_penalty must be finite and non-negative")
    if (
        not math.isfinite(float(args.length_penalty))
        or float(args.length_penalty) < 0.0
    ):
        raise ValueError("length_penalty must be finite and non-negative")

    text = _read_text(args)
    backend = HFHiddenBackend.load(
        str(args.model),
        revision=args.model_revision,
        tokenizer_revision=args.tokenizer_revision,
        device=str(args.device),
        dtype=str(args.dtype),
        local_files_only=bool(args.local_files_only),
        trust_remote_code=bool(args.trust_remote_code),
    )
    input_ids = backend.tokenize(text)
    if int(args.max_input_tokens) > 0:
        input_ids = input_ids[: int(args.max_input_tokens)].contiguous()
    if int(input_ids.numel()) < 2:
        raise ValueError("right-reset chunking needs at least two tokens")

    full_hidden = backend.hidden_for_ids(
        input_ids,
        layer=int(args.layer),
        final_norm_hook=bool(args.final_norm_hook),
    )
    if full_hidden.dim() == 3:
        full_hidden = full_hidden[0]

    scores = right_reset_boundary_strengths(
        backend=backend,
        input_ids=input_ids,
        full_hidden=full_hidden,
        config=config,
    )
    boundary_utility = calibrate_boundary_strengths(
        scores.strength,
        method=str(args.score_normalization),
    )
    try:
        spans = segment_tokens(
            token_count=int(input_ids.numel()),
            strength=boundary_utility,
            min_tokens=int(args.min_tokens),
            max_tokens=int(args.max_tokens_per_chunk),
            target_tokens=int(args.target_tokens),
            segment_penalty=float(args.segment_penalty),
            length_penalty=float(args.length_penalty),
        )
    except ValueError as exc:
        hint = (
            " Try a smaller reset window or --no-require-full-window."
            if bool(args.require_full_window)
            else ""
        )
        raise ValueError(f"could not segment the input: {exc}.{hint}") from exc

    boundary_rows = [
        {
            "edge": int(edge),
            "boundary_token": int(edge) + 1,
            "reset_similarity": score,
            "boundary_utility": boundary_utility[edge],
            "valid": score is not None,
            "right_window_tokens": int(scores.right_window_tokens[edge]),
            "scored_positions": int(scores.scored_positions[edge]),
        }
        for edge, score in enumerate(scores.reset_similarity)
    ]
    chunk_rows = []
    for index, span in enumerate(spans):
        start = int(span.start)
        end = int(span.end)
        chunk_rows.append(
            {
                "index": int(index),
                "start_token": start,
                "end_token": end,
                "token_count": end - start,
                "left_boundary_score": None
                if start <= 0
                else scores.strength[start - 1],
                "left_boundary_utility": None
                if start <= 0
                else boundary_utility[start - 1],
                "right_boundary_score": (
                    None if end >= int(input_ids.numel()) else scores.strength[end - 1]
                ),
                "right_boundary_utility": (
                    None if end >= int(input_ids.numel()) else boundary_utility[end - 1]
                ),
                "preview": _preview(
                    backend, input_ids, start, end, int(args.preview_chars)
                ),
            }
        )

    report = {
        "format": "right_reset.v1",
        "model": str(args.model),
        "model_revision": backend.model_revision,
        "tokenizer_revision": backend.tokenizer_revision,
        "device": str(backend.device),
        "model_dtype": backend.model_dtype,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "input_file": None if args.input_file is None else str(args.input_file),
        "tokens": int(input_ids.numel()),
        "chunks": chunk_rows,
        "boundaries": boundary_rows,
        "config": {
            "layer": int(args.layer),
            "final_norm_hook": bool(args.final_norm_hook),
            "reset_window_tokens": int(args.reset_window_tokens),
            "reset_skip_first": int(args.reset_skip_first),
            "reset_batch_size": int(args.reset_batch_size),
            "require_full_window": bool(args.require_full_window),
            "reset_position_mode": str(args.reset_position_mode),
            "score_normalization": str(args.score_normalization),
            "local_files_only": bool(args.local_files_only),
            "trust_remote_code": bool(args.trust_remote_code),
            "min_tokens": int(args.min_tokens),
            "max_tokens_per_chunk": int(args.max_tokens_per_chunk),
            "target_tokens": int(args.target_tokens),
            "segment_penalty": float(args.segment_penalty),
            "length_penalty": float(args.length_penalty),
        },
        "seconds": float(time.perf_counter() - started),
    }
    if args.output is not None:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Right Reset chunking by counterfactual prefix removal."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face causal LM name or local model path.",
    )
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--text", default=None)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto"
    )
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--trust-remote-code", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument(
        "--final-norm-hook", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-input-tokens", type=int, default=0)
    parser.add_argument("--reset-window-tokens", type=int, default=24)
    parser.add_argument("--reset-skip-first", type=int, default=1)
    parser.add_argument("--reset-batch-size", type=int, default=64)
    parser.add_argument(
        "--require-full-window", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--reset-position-mode", choices=["preserve", "reindex"], default="preserve"
    )
    parser.add_argument(
        "--score-normalization", choices=["percentile", "raw"], default="percentile"
    )
    parser.add_argument("--min-tokens", type=int, default=16)
    parser.add_argument("--max-tokens-per-chunk", type=int, default=192)
    parser.add_argument("--target-tokens", type=int, default=64)
    parser.add_argument("--segment-penalty", type=float, default=0.85)
    parser.add_argument("--length-penalty", type=float, default=0.025)
    parser.add_argument("--preview-chars", type=int, default=160)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    report = chunk_text(parse_args(argv))
    print(
        json.dumps(
            {
                "tokens": report["tokens"],
                "chunks": len(report["chunks"]),
                "seconds": report["seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
