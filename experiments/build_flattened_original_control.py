"""Build the layout-erasure-only control for the OCR curation benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def flatten_original_stream(stream: dict[str, Any]) -> dict[str, Any]:
    records = [
        normalize_text(str(stream["text"])[int(start) : int(end)])
        for start, end in stream["record_char_spans"]
    ]
    if not records or any(not value for value in records):
        raise ValueError(f"empty source record in {stream.get('stream_id', '<unknown>')}")
    parts: list[str] = []
    spans: list[list[int]] = []
    cursor = 0
    for index, text in enumerate(records):
        if index:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.append([start, cursor])
    flattened = "".join(parts)
    return {
        **stream,
        "text": flattened,
        "record_char_spans": spans,
        "ocr_record_texts": records,
        "ocr": {
            "character_sequence_ratio": 1.0,
            "mean_confidence": None,
            "observations": None,
            "ocr_words": len(flattened.split()),
            "original_words": len(flattened.split()),
            "pages": None,
            "uncontained_observations": None,
        },
    }


def build_control(source_path: Path, streams: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "condition": "flattened_original",
        "flattening": (
            "Exact source-record texts joined in their frozen order with one ASCII space; "
            "record joins are retained only as evaluation labels and supplied to no method."
        ),
        "render": None,
        "source_sha256": sha256_file(source_path),
        "source_streams": str(source_path),
        "streams": [flatten_original_stream(stream) for stream in streams],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--streams-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    streams = json.loads(args.streams_path.read_text(encoding="utf-8"))
    if not isinstance(streams, list):
        raise TypeError("source streams must be a JSON list")
    payload = build_control(args.streams_path, streams)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_path.with_suffix(args.output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output_path)


if __name__ == "__main__":
    main()
