"""Build canonical Wiki-727K calibration and Wiki-50 evaluation corpora.

The source archives are obtained from the original authors.  Generated corpora
contain source text and therefore belong in an ignored local results directory;
the accompanying manifests contain only IDs, boundaries, counts, and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from experiments.run_ocr_curation_benchmark import atomic_json

OFFICIAL_REPOSITORY = "https://github.com/koomri/text-segmentation"
OFFICIAL_ARCHIVE_URL = (
    "https://www.dropbox.com/sh/k3jh0fjbyr0gw0a/AADzAd9SDTrBnvs1qLCJY5cza?dl=1"
)
SECTION_RE = re.compile(r"^========,(\d+),(.*)$")
LIST_MARKER = "***LIST***"
SPECIAL_MARKERS = (LIST_MARKER, "***formula***", "***codice***")


def normalize_sentence(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_official_sentence(value: str) -> str | None:
    """Match the special-token handling in the authors' evaluation loader."""

    sentence = normalize_sentence(value)
    if sentence == f"{LIST_MARKER}.":
        return None
    for marker in SPECIAL_MARKERS:
        sentence = sentence.replace(marker, "")
    sentence = normalize_sentence(sentence)
    return sentence if re.search(r"\w", sentence, flags=re.UNICODE) else None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def segment_lengths(sentence_count: int, internal_boundaries: list[int]) -> list[int]:
    ends = [int(value) for value in internal_boundaries] + [int(sentence_count) - 1]
    starts = [0] + [value + 1 for value in internal_boundaries]
    lengths = [end - start + 1 for start, end in zip(starts, ends)]
    if any(value <= 0 for value in lengths) or sum(lengths) != int(sentence_count):
        raise ValueError("invalid sentence segmentation")
    return lengths


def parse_official_article(
    text: str,
    *,
    document_id: str,
    archive_member: str,
    remove_preface: bool = True,
) -> dict[str, Any]:
    """Collapse the official hierarchy to top-level (level-2) sections.

    Level 1 is the Wikipedia preface. Level 2 begins a top-level section, and
    deeper sections are folded into their containing level-2 section. This
    matches the low-granularity loader used for the published Wiki-50 result.
    """

    sections: list[list[str]] = []
    current: list[str] | None = None
    in_preface = False
    saw_preface = False
    for raw_line in text.splitlines():
        match = SECTION_RE.match(raw_line)
        if match:
            level = int(match.group(1))
            if level == 1:
                saw_preface = True
                in_preface = True
                if not remove_preface:
                    if current:
                        sections.append(current)
                    current = []
            elif level == 2:
                in_preface = False
                if current:
                    sections.append(current)
                current = []
            continue
        sentence = clean_official_sentence(raw_line)
        if sentence is None:
            continue
        if remove_preface and in_preface:
            continue
        if current is None:
            raise ValueError(
                f"{archive_member}: sentence occurs before a recognized section"
            )
        current.append(sentence)
    if current:
        sections.append(current)
    if not saw_preface:
        raise ValueError(f"{archive_member}: missing level-1 preface")
    if not sections or any(not section for section in sections):
        raise ValueError(f"{archive_member}: no nonempty top-level sections")

    sentences = [sentence for section in sections for sentence in section]
    running = 0
    internal: list[int] = []
    for section in sections[:-1]:
        running += len(section)
        internal.append(running - 1)
    lengths = [len(section) for section in sections]
    if lengths != segment_lengths(len(sentences), internal):
        raise AssertionError("section flattening produced inconsistent boundaries")
    return {
        "document_id": str(document_id),
        "archive_member": str(archive_member),
        "sentences": sentences,
        "internal_boundary_sentences": internal,
        "segment_sentence_lengths": lengths,
    }


def _article_members(
    archive: tarfile.TarFile,
    *,
    prefix: str,
) -> Iterable[tarfile.TarInfo]:
    for member in archive:
        if member.isfile() and member.name.startswith(prefix):
            yield member


def load_wiki50(path: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    with tarfile.open(path, "r:bz2") as archive:
        members = list(_article_members(archive, prefix="data/"))
        members.sort(key=lambda member: int(Path(member.name).name))
        for member in members:
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"could not read {member.name}")
            documents.append(
                parse_official_article(
                    stream.read().decode("utf-8"),
                    document_id=Path(member.name).name,
                    archive_member=member.name,
                )
            )
    if len(documents) != 50:
        raise ValueError(f"expected 50 Wiki-50 articles, found {len(documents)}")
    return documents


def load_calibration(
    path: Path,
    *,
    document_count: int,
) -> list[dict[str, Any]]:
    """Read the first N development articles in the pinned archive order."""

    documents: list[dict[str, Any]] = []
    with tarfile.open(path, "r|bz2") as archive:
        for member in _article_members(archive, prefix="wiki_727/dev/"):
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"could not read {member.name}")
            documents.append(
                parse_official_article(
                    stream.read().decode("utf-8"),
                    document_id=Path(member.name).name,
                    archive_member=member.name,
                )
            )
            if len(documents) == int(document_count):
                break
    if len(documents) != int(document_count):
        raise ValueError(
            f"expected {document_count} calibration articles, found {len(documents)}"
        )
    return documents


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def corpus_payload(
    documents: list[dict[str, Any]],
    *,
    archive_path: Path,
    archive_sha256: str,
    split: str,
    selection: str,
) -> dict[str, Any]:
    return {
        "format": "right_reset.wiki50_corpus.v1",
        "source": {
            "dataset": "Wiki-727K",
            "official_repository": OFFICIAL_REPOSITORY,
            "official_archive_url": OFFICIAL_ARCHIVE_URL,
            "archive_filename": archive_path.name,
            "archive_sha256": archive_sha256,
            "split": split,
            "selection": selection,
            "documents_sha256": canonical_sha256(documents),
            "hierarchy": "top-level (level 2), with the level-1 preface removed",
            "special_tokens": (
                "standalone list placeholders removed; list, formula, and code "
                "placeholder strings stripped, matching the authors' evaluation loader"
            ),
        },
        "documents": documents,
    }


def text_free_manifest(corpus: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": "right_reset.wiki50_manifest.v1",
        "source": dict(corpus["source"]),
        "documents": [
            {
                "document_id": document["document_id"],
                "archive_member": document["archive_member"],
                "sentence_count": len(document["sentences"]),
                "internal_boundary_sentences": list(
                    document["internal_boundary_sentences"]
                ),
                "segment_sentence_lengths": list(document["segment_sentence_lengths"]),
                "text_sha256": hashlib.sha256(
                    "\n".join(document["sentences"]).encode("utf-8")
                ).hexdigest(),
            }
            for document in corpus["documents"]
        ],
    }


def corpus_summary(corpus: dict[str, Any]) -> dict[str, Any]:
    documents = corpus["documents"]
    section_lengths = [
        length
        for document in documents
        for length in document["segment_sentence_lengths"]
    ]
    return {
        "documents": len(documents),
        "sections": len(section_lengths),
        "sentences": sum(len(document["sentences"]) for document in documents),
        "mean_sections_per_document": len(section_lengths) / len(documents),
        "mean_sentences_per_section": sum(section_lengths) / len(section_lengths),
        "documents_sha256": corpus["source"]["documents_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki727-archive", type=Path, required=True)
    parser.add_argument("--wiki50-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-documents", type=int, default=30)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wiki727_sha = sha256_file(args.wiki727_archive)
    wiki50_sha = sha256_file(args.wiki50_archive)
    calibration = corpus_payload(
        load_calibration(
            args.wiki727_archive,
            document_count=int(args.calibration_documents),
        ),
        archive_path=args.wiki727_archive,
        archive_sha256=wiki727_sha,
        split="development",
        selection=(
            f"first {int(args.calibration_documents)} file members encountered "
            "in the pinned archive"
        ),
    )
    evaluation = corpus_payload(
        load_wiki50(args.wiki50_archive),
        archive_path=args.wiki50_archive,
        archive_sha256=wiki50_sha,
        split="Wiki-50 test subset",
        selection="all 50 articles",
    )
    atomic_json(args.output_dir / "calibration_corpus.json", calibration)
    atomic_json(args.output_dir / "evaluation_corpus.json", evaluation)
    atomic_json(
        args.output_dir / "calibration_manifest.json",
        text_free_manifest(calibration),
    )
    atomic_json(
        args.output_dir / "evaluation_manifest.json",
        text_free_manifest(evaluation),
    )
    print(
        json.dumps(
            {
                "calibration": corpus_summary(calibration),
                "evaluation": corpus_summary(evaluation),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
