"""Build E5-packed flattened-record streams independent of the BGE baseline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

import numpy as np
from transformers import AutoTokenizer

from experiments.build_flattened_original_control import build_control
from experiments.run_open_record_benchmark import (
    DOMAINS,
    Stream,
    group_records,
    load_domain_records,
    serialize_stream,
)
from experiments.run_qasper_retrieval import (
    BGE_MODEL,
    BGE_REVISION,
    CHUNKER_MODEL,
    CHUNKER_REVISION,
    embed_texts,
    load_embedder,
    resolved_device,
)


PROTOCOL_PATH = Path("experiments/independent_adjacency_protocol_v1.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def e5_embeddings(model: Any, texts: Sequence[str], *, prefix: str) -> np.ndarray:
    encoded = model.encode(
        [prefix + str(text) for text in texts],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(encoded, dtype=np.float32)


def add_bge_diagnostics(model: Any, streams: Sequence[Stream]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for stream in streams:
        values = embed_texts(
            model,
            [record.text for record in stream.records],
            query=False,
            model_name=BGE_MODEL,
            batch_size=32,
        )
        bge = [float(np.dot(values[index], values[index + 1])) for index in range(len(values) - 1)]
        serialized = serialize_stream(stream)
        serialized["selection_model"] = "intfloat/e5-base-v2"
        serialized["selection_adjacent_similarities"] = list(stream.adjacent_similarities)
        serialized["bge_adjacent_similarities"] = bge
        output.append(serialized)
    return output


def record_audit(phases: dict[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    ids_by_phase: dict[str, list[str]] = {}
    for phase, streams in phases.items():
        ids_by_phase[phase] = [
            str(record_id) for stream in streams for record_id in stream["record_ids"]
        ]
    calibration = ids_by_phase["calibration"]
    evaluation = ids_by_phase["evaluation"]
    return {
        "calibration_occurrences": len(calibration),
        "calibration_unique": len(set(calibration)),
        "evaluation_occurrences": len(evaluation),
        "evaluation_unique": len(set(evaluation)),
        "cross_phase_overlap": len(set(calibration) & set(evaluation)),
        "passed": (
            len(calibration) == len(set(calibration))
            and len(evaluation) == len(set(evaluation))
            and not (set(calibration) & set(evaluation))
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-path", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--data-dir", type=Path, default=Path("data/beir"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/independent_adjacency_v1"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    construction = protocol["construction"]
    packing_name = str(construction["packing_model"])
    packing_revision = str(construction["packing_revision"])
    packing_prefix = str(construction["packing_prefix"])
    packing_seed = int(construction["construction_seed"])
    device = resolved_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        CHUNKER_MODEL,
        revision=CHUNKER_REVISION,
        local_files_only=args.local_files_only,
    )

    print(f"[model] loading independent packer {packing_name} on {device}", flush=True)
    packer = load_embedder(packing_name, packing_revision, device)
    streams_by_phase: dict[str, list[Stream]] = {}
    excluded: dict[str, set[str]] = defaultdict(set)
    for phase, split, count in (("calibration", "train", 5), ("evaluation", "test", 20)):
        local_streams: list[Stream] = []
        for domain in DOMAINS:
            records = load_domain_records(
                args.data_dir,
                domain,
                split,
                tokenizer,
                excluded_ids=excluded[domain],
            )
            embeddings = e5_embeddings(
                packer, [record.text for record in records], prefix=packing_prefix
            )
            grouped = group_records(
                records,
                embeddings,
                domain=domain,
                phase=phase,
                stream_count=count,
                seed=packing_seed,
            )
            local_streams.extend(grouped)
            if phase == "calibration":
                excluded[domain].update(
                    record.record_id for stream in grouped for record in stream.records
                )
            print(f"[pack] {phase} {domain}: {len(records)} eligible, {len(grouped)} streams", flush=True)
        streams_by_phase[phase] = local_streams
    del packer

    print(f"[model] loading diagnostic baseline {BGE_MODEL} on {device}", flush=True)
    bge = load_embedder(BGE_MODEL, BGE_REVISION, device)
    serialized = {
        phase: add_bge_diagnostics(bge, streams) for phase, streams in streams_by_phase.items()
    }
    del bge, tokenizer

    audit = record_audit(serialized)
    if not audit["passed"]:
        raise ValueError(f"record-independence audit failed: {audit}")
    for phase, values in serialized.items():
        stream_path = args.output_dir / f"{phase}_streams.json"
        corpus_path = args.output_dir / f"{phase}_corpus.json"
        atomic_json(stream_path, values)
        atomic_json(corpus_path, build_control(stream_path, values))

    all_streams = [stream for values in serialized.values() for stream in values]
    all_e5 = [
        float(value)
        for stream in all_streams
        for value in stream["selection_adjacent_similarities"]
    ]
    all_bge = [
        float(value) for stream in all_streams for value in stream["bge_adjacent_similarities"]
    ]
    manifest = {
        "protocol_sha256": sha256_file(args.protocol_path),
        "packing_model": packing_name,
        "packing_revision": packing_revision,
        "bge_diagnostic_model": BGE_MODEL,
        "bge_diagnostic_revision": BGE_REVISION,
        "record_audit": audit,
        "calibration_streams": len(serialized["calibration"]),
        "evaluation_streams": len(serialized["evaluation"]),
        "mean_selection_e5_similarity": statistics.fmean(all_e5),
        "mean_diagnostic_bge_similarity": statistics.fmean(all_bge),
        "files": {
            name: sha256_file(args.output_dir / name)
            for name in (
                "calibration_streams.json",
                "evaluation_streams.json",
                "calibration_corpus.json",
                "evaluation_corpus.json",
            )
        },
    }
    atomic_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
