from __future__ import annotations

import json

import pytest
import torch

from right_reset.cli import chunk_text, parse_args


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
        (("--min-tokens", "8", "--max-tokens-per-chunk", "4"), "max_tokens_per_chunk"),
        (("--min-tokens", "4", "--target-tokens", "2"), "target_tokens"),
        (("--segment-penalty", "-1"), "segment_penalty"),
        (("--length-penalty", "-1"), "length_penalty"),
    ],
)
def test_invalid_cli_configuration_fails_before_model_loading(
    extra: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_text(args_with(*extra))


def test_cli_requires_exactly_one_input_source(tmp_path) -> None:
    with pytest.raises(ValueError, match="provide --text or --input-file"):
        chunk_text(parse_args(["--model", "unused"]))

    path = tmp_path / "input.txt"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="either --text or --input-file"):
        chunk_text(
            parse_args(
                ["--model", "unused", "--text", "text", "--input-file", str(path)]
            )
        )


class ContextFreeBackend:
    device = torch.device("cpu")
    pad_token_id = 0
    model_revision = "model-revision"
    tokenizer_revision = "tokenizer-revision"
    model_dtype = "float32"

    def tokenize(self, _text: str) -> torch.Tensor:
        return torch.arange(1, 13, dtype=torch.long)

    def decode(self, token_ids: torch.Tensor) -> str:
        return " ".join(str(value) for value in token_ids.tolist())

    def hidden_for_ids(
        self,
        input_ids: torch.Tensor,
        *,
        layer: int,
        final_norm_hook: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, final_norm_hook, attention_mask, position_ids
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        values = ids.float()
        return torch.stack([values, values.square() + 1.0], dim=-1)


def test_cli_success_path_emits_chunk_report(monkeypatch, tmp_path) -> None:
    backend = ContextFreeBackend()
    monkeypatch.setattr(
        "right_reset.cli.HFHiddenBackend.load",
        lambda *_args, **_kwargs: backend,
    )
    output = tmp_path / "chunks.json"
    args = parse_args(
        [
            "--model",
            "unused",
            "--text",
            "Alpha beta.",
            "--reset-window-tokens",
            "4",
            "--reset-batch-size",
            "2",
            "--min-tokens",
            "3",
            "--max-tokens-per-chunk",
            "8",
            "--target-tokens",
            "6",
            "--output",
            str(output),
        ]
    )
    report = chunk_text(args)
    assert report["format"] == "right_reset.v1"
    assert report["tokens"] == 12
    assert [(row["start_token"], row["end_token"]) for row in report["chunks"]] == [
        (0, 6),
        (6, 12),
    ]
    assert "atoms" not in report
    assert report["config"]["max_tokens_per_chunk"] == 8
    assert json.loads(output.read_text(encoding="utf-8")) == report
