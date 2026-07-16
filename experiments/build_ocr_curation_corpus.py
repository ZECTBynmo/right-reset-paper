"""Render known record streams, OCR full pages, and flatten away layout metadata.

Run this file with the bundled document-runtime Python because it requires ReportLab.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


PAGE_WIDTH, PAGE_HEIGHT = letter
FONT_PATH = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
FONT_NAME = "OCRCurationTimes"
FONT_SIZE = 9.5
LEADING = 11.5
MARGIN_X = 54.0
MARGIN_Y = 45.0
RECORD_GAP = 13.0
CONDITIONS = {
    "primary_180dpi": {"dpi": 180, "format": "png"},
    "degraded_110dpi": {"dpi": 110, "format": "jpeg", "quality": 45},
    "degraded_85dpi": {"dpi": 85, "format": "jpeg", "quality": 35},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_long_word(word: str, maximum_width: float) -> list[str]:
    if pdfmetrics.stringWidth(word, FONT_NAME, FONT_SIZE) <= maximum_width:
        return [word]
    parts: list[str] = []
    current = ""
    for character in word:
        trial = current + character
        if current and pdfmetrics.stringWidth(trial, FONT_NAME, FONT_SIZE) > maximum_width:
            parts.append(current)
            current = character
        else:
            current = trial
    if current:
        parts.append(current)
    return parts


def wrap_text(text: str, maximum_width: float) -> list[str]:
    words = [part for word in normalize_text(text).split() for part in split_long_word(word, maximum_width)]
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and pdfmetrics.stringWidth(trial, FONT_NAME, FONT_SIZE) > maximum_width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def source_record_texts(stream: dict[str, Any]) -> list[str]:
    return [
        str(stream["text"])[int(start) : int(end)]
        for start, end in stream["record_char_spans"]
    ]


def draw_stream_pdf(stream: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont(FONT_NAME, str(FONT_PATH)))
    document = canvas.Canvas(str(path), pagesize=letter, pageCompression=1)
    document.setTitle(f"OCR curation stream {stream['stream_id']}")
    page = 1
    cursor_y = PAGE_HEIGHT - MARGIN_Y
    geometry: list[dict[str, Any]] = []
    maximum_width = PAGE_WIDTH - 2 * MARGIN_X
    for record_index, text in enumerate(source_record_texts(stream)):
        lines = wrap_text(text, maximum_width)
        block_height = (len(lines) - 1) * LEADING + FONT_SIZE
        if cursor_y - block_height < MARGIN_Y:
            document.showPage()
            page += 1
            cursor_y = PAGE_HEIGHT - MARGIN_Y
        document.setFont(FONT_NAME, FONT_SIZE)
        baseline = cursor_y
        for line in lines:
            document.drawString(MARGIN_X, baseline, line)
            baseline -= LEADING
        bottom = baseline + LEADING - 0.35 * FONT_SIZE
        top = cursor_y + 0.85 * FONT_SIZE
        geometry.append(
            {
                "record_index": record_index,
                "page": page,
                "x": MARGIN_X / PAGE_WIDTH,
                "y": bottom / PAGE_HEIGHT,
                "width": maximum_width / PAGE_WIDTH,
                "height": (top - bottom) / PAGE_HEIGHT,
                "lines": len(lines),
            }
        )
        cursor_y = bottom - RECORD_GAP
    document.save()
    return geometry


def render_pdf(pdf_path: Path, prefix: Path, condition: str, render_binary: str) -> list[Path]:
    settings = CONDITIONS[condition]
    command = [render_binary, "-r", str(settings["dpi"])]
    extension = str(settings["format"])
    if extension == "png":
        command.append("-png")
    else:
        command.extend(["-jpeg", "-jpegopt", f"quality={settings['quality']}"])
    command.extend([str(pdf_path), str(prefix)])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    suffix = ".png" if extension == "png" else ".jpg"
    pages = sorted(prefix.parent.glob(prefix.name + "-*" + suffix))
    if not pages:
        raise RuntimeError(f"rendering produced no pages for {pdf_path}")
    return pages


def compile_vision(source: Path, binary: Path) -> None:
    if binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
        return
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["swiftc", "-O", str(source), "-o", str(binary)], check=True)


def run_vision(binary: Path, images: Sequence[Path]) -> dict[str, list[dict[str, Any]]]:
    completed = subprocess.run(
        [str(binary), *(str(path.resolve()) for path in images)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pages = json.loads(completed.stdout)
    return {str(Path(page["path"]).resolve()): page["observations"] for page in pages}


def center_distance(box: dict[str, Any], observation: dict[str, Any]) -> float:
    center_y = float(observation["y"]) + float(observation["height"]) / 2
    box_center = float(box["y"]) + float(box["height"]) / 2
    return abs(center_y - box_center)


def assign_observations(
    stream: dict[str, Any],
    geometry: Sequence[dict[str, Any]],
    page_images: Sequence[Path],
    observations: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    by_record: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(stream["record_char_spans"]))
    }
    uncontained = 0
    for page_number, image in enumerate(page_images, start=1):
        boxes = [box for box in geometry if int(box["page"]) == page_number]
        if not boxes:
            continue
        for observation in observations[str(image.resolve())]:
            center_x = float(observation["x"]) + float(observation["width"]) / 2
            center_y = float(observation["y"]) + float(observation["height"]) / 2
            contained = [
                box
                for box in boxes
                if float(box["x"]) - 0.01 <= center_x <= float(box["x"]) + float(box["width"]) + 0.01
                and float(box["y"]) - 0.01 <= center_y <= float(box["y"]) + float(box["height"]) + 0.01
            ]
            if contained:
                target = min(contained, key=lambda box: center_distance(box, observation))
            else:
                target = min(boxes, key=lambda box: center_distance(box, observation))
                uncontained += 1
            by_record[int(target["record_index"])].append(observation)

    record_texts = []
    confidences = []
    for record_index in range(len(by_record)):
        local = sorted(
            by_record[record_index],
            key=lambda value: (-float(value["y"]), float(value["x"])),
        )
        text = normalize_text(" ".join(str(value["text"]) for value in local))
        if not text:
            raise ValueError(f"OCR produced no text for {stream['stream_id']} record {record_index}")
        record_texts.append(text)
        confidences.extend(float(value["confidence"]) for value in local)

    parts: list[str] = []
    spans: list[list[int]] = []
    cursor = 0
    for index, text in enumerate(record_texts):
        if index:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.append([start, cursor])
    flattened = "".join(parts)
    original = normalize_text(" ".join(source_record_texts(stream)))
    return {
        **stream,
        "text": flattened,
        "record_char_spans": spans,
        "ocr_record_texts": record_texts,
        "ocr": {
            "mean_confidence": sum(confidences) / len(confidences),
            "observations": len(confidences),
            "uncontained_observations": uncontained,
            "character_sequence_ratio": SequenceMatcher(
                None, original.lower(), flattened.lower(), autojunk=False
            ).ratio(),
            "original_words": len(original.split()),
            "ocr_words": len(flattened.split()),
            "pages": len(page_images),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--streams-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--max-streams", type=int)
    parser.add_argument("--render-binary", default="pdftoppm")
    parser.add_argument("--vision-source", type=Path, default=Path("experiments/vision_ocr.swift"))
    parser.add_argument("--vision-binary", type=Path, default=Path("tmp/pdfs/vision_ocr"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    streams = json.loads(args.streams_path.read_text(encoding="utf-8"))
    if args.max_streams is not None:
        streams = streams[: args.max_streams]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    compile_vision(args.vision_source, args.vision_binary)
    metadata: dict[str, Any] = {}
    images: list[Path] = []
    for index, stream in enumerate(streams, start=1):
        stream_id = str(stream["stream_id"])
        pdf_path = args.work_dir / f"{stream_id}.pdf"
        geometry = draw_stream_pdf(stream, pdf_path)
        page_images = render_pdf(
            pdf_path,
            args.work_dir / stream_id,
            args.condition,
            args.render_binary,
        )
        metadata[stream_id] = {
            "stream": stream,
            "pdf": str(pdf_path),
            "geometry": geometry,
            "images": [str(value) for value in page_images],
        }
        images.extend(page_images)
        print(f"[render {index}/{len(streams)}] {stream_id}: {len(page_images)} pages", flush=True)
    print(f"[ocr] {len(images)} pages", flush=True)
    observations = run_vision(args.vision_binary, images)
    output = []
    for index, stream in enumerate(streams, start=1):
        local = metadata[str(stream["stream_id"])]
        output.append(
            assign_observations(
                stream,
                local["geometry"],
                [Path(value) for value in local["images"]],
                observations,
            )
        )
        print(f"[flatten {index}/{len(streams)}] {stream['stream_id']}", flush=True)
    payload = {
        "condition": args.condition,
        "source_streams": str(args.streams_path),
        "source_sha256": sha256_file(args.streams_path),
        "render": {
            **CONDITIONS[args.condition],
            "font": str(FONT_PATH),
            "font_size": FONT_SIZE,
            "leading": LEADING,
            "record_gap": RECORD_GAP,
            "layout": "one column; records never split across pages",
        },
        "flattening": "OCR observations assigned to hidden source boxes for gold alignment, ordered top-to-bottom, then joined with one ASCII space; geometry and line/page breaks are withheld from chunkers.",
        "streams": output,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"streams": len(output), "condition": args.condition}, sort_keys=True))


if __name__ == "__main__":
    main()
