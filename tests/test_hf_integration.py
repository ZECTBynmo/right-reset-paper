import json
import os

import pytest

from right_reset.cli import chunk_text, parse_args


@pytest.mark.skipif(
    not os.environ.get("RIGHT_RESET_TEST_MODEL"),
    reason="set RIGHT_RESET_TEST_MODEL to a real Hugging Face causal LM to run this test",
)
@pytest.mark.parametrize("final_norm_hook", [False, True])
def test_right_reset_with_real_hf_model(tmp_path, final_norm_hook: bool) -> None:
    output = tmp_path / f"chunks-{int(final_norm_hook)}.json"
    argv = [
        "--model",
        os.environ["RIGHT_RESET_TEST_MODEL"],
        "--text",
        "Alpha beta gamma. Delta epsilon zeta.",
        "--max-input-tokens",
        "24",
        "--reset-window-tokens",
        "4",
        "--reset-batch-size",
        "4",
        "--min-tokens",
        "2",
        "--max-tokens-per-chunk",
        "12",
        "--target-tokens",
        "6",
        "--output",
        str(output),
    ]
    if final_norm_hook:
        argv.append("--final-norm-hook")
    args = parse_args(argv)
    report = chunk_text(args)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert report["format"] == "right_reset.v1"
    assert saved == report
    assert report["tokens"] >= 2
    assert report["chunks"]
    assert len(report["boundaries"]) == report["tokens"] - 1
    assert any(row["valid"] for row in report["boundaries"])
    assert report["boundaries"][-1]["valid"] is False
    assert report["boundaries"][-1]["reset_similarity"] is None
    assert report["chunks"][0]["start_token"] == 0
    assert report["chunks"][-1]["end_token"] == report["tokens"]
    assert all(2 <= chunk["token_count"] <= 12 for chunk in report["chunks"])
    assert all(
        row["boundary_utility"] is None or 0.0 <= row["boundary_utility"] <= 1.0
        for row in report["boundaries"]
    )
    assert all(
        left["end_token"] == right["start_token"]
        for left, right in zip(report["chunks"], report["chunks"][1:])
    )
    assert output.exists()
