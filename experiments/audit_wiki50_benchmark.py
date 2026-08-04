"""Audit a completed Wiki-50 run and emit text-free result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from experiments.run_ocr_curation_benchmark import atomic_json
from experiments.run_wiki50_benchmark import (
    SCORE_METHODS,
    aggregate_rows,
    document_text_sha256,
    load_corpus,
    metric_parts,
    read_method_scores,
    score_path,
)


def load_strict_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"{path}: non-finite JSON constant {value}")

    with path.open() as stream:
        return json.load(stream, parse_constant=reject_constant)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_manifest(
    corpus: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    documents = corpus["documents"]
    entries = manifest["documents"]
    if len(documents) != len(entries):
        raise ValueError("manifest and corpus document counts differ")
    by_id = {str(value["document_id"]): value for value in entries}
    for document in documents:
        document_id = str(document["document_id"])
        entry = by_id.get(document_id)
        if entry is None:
            raise ValueError(f"manifest omits {document_id}")
        expected = {
            "sentence_count": len(document["sentences"]),
            "internal_boundary_sentences": document["internal_boundary_sentences"],
            "segment_sentence_lengths": document["segment_sentence_lengths"],
            "text_sha256": document_text_sha256(document),
        }
        for key, value in expected.items():
            if entry[key] != value:
                raise ValueError(f"manifest mismatch for {document_id}/{key}")


def score_runtime(
    output_dir: Path,
    *,
    scorer: str,
    documents_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, float]:
    values = []
    for split, documents in documents_by_split.items():
        for document in documents:
            path = score_path(output_dir, scorer, split, str(document["document_id"]))
            result = load_strict_json(path)
            if "text" in result or "sentences" in result:
                raise ValueError(f"source text leaked into {path}")
            if result["text_sha256"] != document_text_sha256(document):
                raise ValueError(f"score hash mismatch in {path}")
            values.append(float(result["runtime_seconds"]))
    return {
        "documents": len(values),
        "total_scoring_seconds": sum(values),
        "mean_scoring_seconds": statistics.fmean(values),
        "median_scoring_seconds": statistics.median(values),
        "maximum_scoring_seconds": max(values),
    }


def exact_count_diagnostic(
    documents: list[dict[str, Any]],
    scores: dict[str, dict[str, dict[int, float]]],
) -> dict[str, dict[str, float]]:
    output = {}
    for method in SCORE_METHODS:
        rows = []
        for document in documents:
            document_id = str(document["document_id"])
            gold = {int(value) for value in document["internal_boundary_sentences"]}
            values = scores[method][document_id]
            predicted = set(
                sorted(values, key=lambda edge: (-values[edge], edge))[: len(gold)]
            )
            rows.append(metric_parts(len(document["sentences"]), predicted, gold))
        output[method] = aggregate_rows(rows)
    return output


def no_cut_diagnostic(
    documents: list[dict[str, Any]],
) -> dict[str, float]:
    rows = []
    for document in documents:
        gold = {int(value) for value in document["internal_boundary_sentences"]}
        rows.append(metric_parts(len(document["sentences"]), set(), gold))
    return aggregate_rows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()

    corpora = {
        split: load_corpus(args.corpus_dir / f"{split}_corpus.json")
        for split in ("calibration", "evaluation")
    }
    for split, corpus in corpora.items():
        manifest = load_strict_json(args.corpus_dir / f"{split}_manifest.json")
        audit_manifest(corpus, manifest)
    calibration_ids = {
        str(value["document_id"]) for value in corpora["calibration"]["documents"]
    }
    evaluation_ids = {
        str(value["document_id"]) for value in corpora["evaluation"]["documents"]
    }
    if calibration_ids & evaluation_ids:
        raise ValueError("calibration and evaluation document IDs overlap")

    evaluation = load_strict_json(args.output_dir / "evaluation.json")
    protocol_sha = sha256_file(args.protocol)
    if evaluation["protocol_sha256"] != protocol_sha:
        raise ValueError("evaluation protocol hash mismatch")
    documents_by_split = {
        split: corpus["documents"] for split, corpus in corpora.items()
    }
    runtime = {
        scorer: score_runtime(
            args.output_dir,
            scorer=scorer,
            documents_by_split=documents_by_split,
        )
        for scorer in ("qwen", "bge", "lexical")
    }
    evaluation_scores = read_method_scores(
        args.output_dir,
        split="evaluation",
        documents=corpora["evaluation"]["documents"],
    )
    diagnostic = {
        "no_cuts": no_cut_diagnostic(corpora["evaluation"]["documents"]),
        "exact_gold_count_top_score": exact_count_diagnostic(
            corpora["evaluation"]["documents"], evaluation_scores
        ),
        "warning": (
            "The exact-count diagnostic receives each document's gold number of "
            "sections and is not an operational result."
        ),
    }
    audit = {
        "format": "right_reset.wiki50_audit.v1",
        "status": "passed",
        "protocol": str(args.protocol),
        "protocol_sha256": protocol_sha,
        "corpora": {
            split: {
                "documents": len(corpus["documents"]),
                "sections": sum(
                    len(value["segment_sentence_lengths"])
                    for value in corpus["documents"]
                ),
                "sentences": sum(
                    len(value["sentences"]) for value in corpus["documents"]
                ),
                "documents_sha256": corpus["source"]["documents_sha256"],
            }
            for split, corpus in corpora.items()
        },
        "calibration_evaluation_id_overlap": 0,
        "strict_json": True,
        "source_text_in_score_artifacts": False,
        "scoring_runtime_excluding_model_load": runtime,
        "primary_summary": evaluation["summary"],
        "paired": evaluation["right_reset_pairwise"],
        "published_reference_Pk": evaluation["published_reference_Pk"],
        "diagnostic": diagnostic,
        "artifact_sha256": {
            "evaluation.json": sha256_file(args.output_dir / "evaluation.json"),
            "qwen_run_metadata.json": sha256_file(
                args.output_dir / "qwen_run_metadata.json"
            ),
        },
    }
    atomic_json(args.output_dir / "audit.json", audit)

    rr = evaluation["summary"]["right_reset"]
    bge = evaluation["summary"]["bge_boundary"]
    supervised = evaluation["published_reference_Pk"]["Koshorek_supervised_model"]
    no_cut = diagnostic["no_cuts"]
    exact = diagnostic["exact_gold_count_top_score"]
    lines = [
        "# Wiki-50 exploratory benchmark",
        "",
        "Audit status: passed.",
        "",
        "## Operational result",
        "",
        (
            f"- Right Reset Pk: {rr['Pk']:.4f} "
            f"(95% bootstrap interval {rr['Pk_interval'][0]:.4f}–"
            f"{rr['Pk_interval'][1]:.4f})"
        ),
        f"- BGE boundary Pk: {bge['Pk']:.4f}",
        f"- No-cut diagnostic Pk: {no_cut['Pk']:.4f}",
        f"- Published supervised Wiki-727K model Pk: {supervised:.4f}",
        "",
        (
            "RR and BGE have nearly identical point estimates under independently "
            "calibrated thresholds, and their paired interval includes zero. Both "
            "undersegment, and neither is competitive with the published supervised "
            "model on ordinary Wikipedia sectioning."
        ),
        "",
        "## Score-ranking diagnostic",
        "",
        "When supplied the gold section count (not an operational setting), Pk is:",
        "",
        *[f"- {method}: {values['Pk']:.4f}" for method, values in exact.items()],
        "",
        (
            "This benchmark is scope evidence rather than support for an "
            "RR-superiority claim."
        ),
    ]
    report_path = args.output_dir / "report.md"
    temporary = report_path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(
        json.dumps(
            {"status": "passed", "audit": str(args.output_dir / "audit.json")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
