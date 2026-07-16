from __future__ import annotations

import pytest

from right_reset_atomizer.cli import atomize, parse_args


def args_with(*extra: str):
    return parse_args(["--model", "unused", "--text", "Alpha beta.", *extra])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--reset-window-tokens", "0"), "reset_window_tokens"),
        (("--reset-window-tokens", "2", "--reset-skip-first", "2"), "reset_skip_first"),
        (("--reset-batch-size", "0"), "reset_batch_size"),
        (("--layer", "2", "--final-norm-hook"), "layer must be -1"),
        (("--max-input-tokens", "-1"), "max_input_tokens"),
        (("--preview-chars", "-1"), "preview_chars"),
        (("--min-tokens", "0"), "min_tokens"),
        (("--min-tokens", "8", "--max-tokens-per-atom", "4"), "max_tokens_per_atom"),
        (("--min-tokens", "4", "--target-tokens", "2"), "target_tokens"),
        (("--segment-penalty", "-1"), "segment_penalty"),
        (("--length-penalty", "-1"), "length_penalty"),
    ],
)
def test_invalid_cli_configuration_fails_before_model_loading(
    extra: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        atomize(args_with(*extra))


def test_cli_requires_exactly_one_input_source(tmp_path) -> None:
    with pytest.raises(ValueError, match="provide --text or --input-file"):
        atomize(parse_args(["--model", "unused"]))

    path = tmp_path / "input.txt"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="either --text or --input-file"):
        atomize(
            parse_args(
                ["--model", "unused", "--text", "text", "--input-file", str(path)]
            )
        )
