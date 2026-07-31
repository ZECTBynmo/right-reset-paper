"""Create text-free manifests from locally generated benchmark corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_INPUTS = {
    "bge_calibration_degraded_110": Path(
        "results/ocr_curation_corpora/calibration_degraded_110.json"
    ),
    "bge_calibration_flattened_original": Path(
        "results/ocr_curation_corpora/calibration_flattened_original.json"
    ),
    "bge_calibration_primary": Path(
        "results/ocr_curation_corpora/calibration_primary.json"
    ),
    "bge_evaluation_degraded_110": Path(
        "results/ocr_curation_corpora/evaluation_degraded_110.json"
    ),
    "bge_evaluation_flattened_original": Path(
        "results/ocr_curation_corpora/evaluation_flattened_original.json"
    ),
    "bge_evaluation_primary": Path(
        "results/ocr_curation_corpora/evaluation_primary.json"
    ),
    "e5_calibration": Path("results/independent_adjacency_v1/calibration_corpus.json"),
    "e5_evaluation": Path("results/independent_adjacency_v1/evaluation_corpus.json"),
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(str(value).encode("utf-8"))


def redact_query(value: dict[str, Any]) -> dict[str, Any]:
    output = {key: item for key, item in value.items() if key != "text"}
    if "text" in value:
        output["text_sha256"] = sha256_text(value["text"])
    return output


def redact_stream(value: dict[str, Any]) -> dict[str, Any]:
    excluded = {"text", "ocr_record_texts", "queries"}
    output = {key: item for key, item in value.items() if key not in excluded}
    if "text" in value:
        output["text_sha256"] = sha256_text(value["text"])
    if "ocr_record_texts" in value:
        output["record_text_sha256"] = [
            sha256_text(text) for text in value["ocr_record_texts"]
        ]
    if "queries" in value:
        output["queries"] = [redact_query(query) for query in value["queries"]]
    return output


def redact_corpus(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    output = {key: value for key, value in payload.items() if key != "streams"}
    output.update(
        {
            "format": "right_reset.text_free_corpus_manifest.v1",
            "public_release_redacted": True,
            "source_file_sha256": sha256_bytes(raw),
            "streams": [redact_stream(stream) for stream in payload["streams"]],
        }
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/corpus_manifests"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in DEFAULT_INPUTS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is absent; rebuild the local corpus before regenerating manifests"
            )
        output = redact_corpus(path)
        destination = args.output_dir / f"{name}.json"
        destination.write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"{path} -> {destination}")


if __name__ == "__main__":
    main()
