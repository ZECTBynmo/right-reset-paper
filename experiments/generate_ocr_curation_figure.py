"""Generate the paper's qualitative OCR-curation segmentation figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


RESULTS_PATH = Path("results/ocr_curation_extension_v1_primary/stream_results.json")
OUTPUT_PATH = Path("paper/figures/ocr_curation_examples.png")

EXAMPLES = (
    ("evaluation_scifact_008", "RR success: four related biomedical records"),
    ("evaluation_nfcorpus_000", "RR failure: three related cancer records"),
)

ROWS = (
    ("Gold records", "oracle_records"),
    ("Right Reset", "right_reset"),
    ("Embedding", "embedding_boundary"),
    ("Passive NLL", "passive_surprisal"),
    ("Sentence", "sentence_192"),
    ("Fixed grid", "fixed_192"),
)

GOLD_COLORS = ("#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EF4444", "#06B6D4")
CHUNK_COLORS = ("#DCE8FA", "#9FBFEB")
WIDTH = 1600
HEIGHT = 1040
PLOT_LEFT = 300
PLOT_RIGHT = 1535
FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
FONT_BOLD_PATH = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    preferred = FONT_BOLD_PATH if bold else FONT_PATH
    fallback = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(preferred if preferred.exists() else fallback), size=size)


def draw_example(draw: ImageDraw.ImageDraw, result: dict, title: str, top: int) -> None:
    token_count = int(result["tokens"])
    gold_boundaries = [int(span[1]) for span in result["gold_spans"][:-1]]
    plot_width = PLOT_RIGHT - PLOT_LEFT
    row_height = 53
    bar_height = 34
    first_row_y = top + 74
    bottom = first_row_y + (len(ROWS) - 1) * row_height + bar_height // 2

    def x_position(token: int) -> int:
        return PLOT_LEFT + round((int(token) / token_count) * plot_width)

    draw.text((85, top), title, fill="#111827", font=font(27, bold=True))

    for boundary in gold_boundaries:
        x = x_position(boundary)
        for y in range(first_row_y - 22, bottom + 1, 12):
            draw.line((x, y, x, min(y + 5, bottom)), fill="#9CA3AF", width=2)

    for row_index, (label, method) in enumerate(ROWS):
        y = first_row_y + row_index * row_height
        spans = result["gold_spans"] if method == "oracle_records" else result["methods"][method]["spans"]
        for span_index, (start, end) in enumerate(spans):
            color = GOLD_COLORS[span_index % len(GOLD_COLORS)] if method == "oracle_records" else CHUNK_COLORS[span_index % 2]
            draw.rectangle(
                (x_position(start), y - bar_height // 2, x_position(end), y + bar_height // 2),
                fill=color,
                outline="white",
                width=2,
            )
        label_box = draw.textbbox((0, 0), label, font=font(23))
        draw.text((PLOT_LEFT - 18 - (label_box[2] - label_box[0]), y - 13), label, fill="#111827", font=font(23))

    axis_y = bottom + 26
    draw.line((PLOT_LEFT, axis_y, PLOT_RIGHT, axis_y), fill="#9CA3AF", width=2)
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        token = round(token_count * fraction)
        x = x_position(token)
        draw.line((x, axis_y, x, axis_y + 8), fill="#6B7280", width=2)
        value = str(token)
        box = draw.textbbox((0, 0), value, font=font(18))
        draw.text((x - (box[2] - box[0]) / 2, axis_y + 10), value, fill="#4B5563", font=font(18))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    heading = "RR segments flattened OCR text without record counts or layout metadata"
    heading_box = draw.textbbox((0, 0), heading, font=font(31, bold=True))
    draw.text(((WIDTH - (heading_box[2] - heading_box[0])) / 2, 28), heading, fill="#111827", font=font(31, bold=True))
    for top, (stream_id, title) in zip((105, 555), EXAMPLES, strict=True):
        draw_example(draw, results[stream_id], title, top)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, dpi=(220, 220))


if __name__ == "__main__":
    main()
