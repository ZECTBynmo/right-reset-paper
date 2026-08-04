"""Verify that released result artifacts contain no benchmark source text."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FORBIDDEN_KEYS = {
    "content",
    "document_text",
    "ocr_record_texts",
    "original_record_texts",
    "query_text",
    "record_texts",
    "text",
}

FORBIDDEN_PATHS = (
    Path("results/ocr_curation_corpora"),
    Path("results/wiki50_v2_data"),
    Path("results/independent_adjacency_v1/calibration_corpus.json"),
    Path("results/independent_adjacency_v1/calibration_streams.json"),
    Path("results/independent_adjacency_v1/evaluation_corpus.json"),
    Path("results/independent_adjacency_v1/evaluation_streams.json"),
)


def walk_keys(value: Any, path: str = "") -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}/{key}"
            if key in FORBIDDEN_KEYS:
                yield child
            yield from walk_keys(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk_keys(item, f"{path}/{index}")


def load_json_payloads(path: Path) -> Iterable[Any]:
    if path.suffix == ".json":
        yield json.loads(path.read_text(encoding="utf-8"))
        return
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc


def audit_public_release(root: Path) -> dict[str, Any]:
    root = root.resolve()
    results = root / "results"
    violations: list[str] = []

    for relative in FORBIDDEN_PATHS:
        if (root / relative).exists():
            violations.append(f"raw benchmark artifact exists: {relative}")

    inspected = 0
    for path in sorted([*results.rglob("*.json"), *results.rglob("*.jsonl")]):
        for payload in load_json_payloads(path):
            inspected += 1
            for key_path in walk_keys(payload):
                violations.append(
                    f"forbidden source-text field in {path.relative_to(root)}{key_path}"
                )

    for path in sorted(results.rglob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
        forbidden = FORBIDDEN_KEYS.intersection(header)
        if forbidden:
            violations.append(
                f"forbidden source-text columns in {path.relative_to(root)}: "
                + ", ".join(sorted(forbidden))
            )

    manifests = sorted((results / "corpus_manifests").glob("*.json"))
    if len(manifests) != 8:
        violations.append(f"expected 8 text-free manifests, found {len(manifests)}")
    for path in manifests:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != "right_reset.text_free_corpus_manifest.v1":
            violations.append(f"unexpected manifest format: {path.relative_to(root)}")
        if payload.get("public_release_redacted") is not True:
            violations.append(
                f"manifest is not marked redacted: {path.relative_to(root)}"
            )
        if len(str(payload.get("source_file_sha256", ""))) != 64:
            violations.append(f"manifest lacks source hash: {path.relative_to(root)}")

    return {
        "format": "right_reset.public_release_audit.v1",
        "inspected_payloads": inspected,
        "manifest_count": len(manifests),
        "violations": violations,
        "passed": not violations,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def main() -> None:
    report = audit_public_release(parse_args().root)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
