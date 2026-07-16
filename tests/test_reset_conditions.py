from __future__ import annotations

import torch

from experiments.run_reset_conditions import condition_prefix, cut_overlap


def test_condition_prefixes() -> None:
    ids = torch.arange(20)
    assert condition_prefix(
        "empty", ids=ids, right_start=12, bos_token_id=99, separator_ids=[7], local_tokens=8
    ).tolist() == []
    assert condition_prefix(
        "separator", ids=ids, right_start=12, bos_token_id=99, separator_ids=[7], local_tokens=8
    ).tolist() == [7]
    assert condition_prefix(
        "bos", ids=ids, right_start=12, bos_token_id=99, separator_ids=[7], local_tokens=8
    ).tolist() == [99]
    assert condition_prefix(
        "local8", ids=ids, right_start=12, bos_token_id=99, separator_ids=[7], local_tokens=8
    ).tolist() == list(range(4, 12))


def test_missing_bos_skips_condition() -> None:
    assert condition_prefix(
        "bos",
        ids=torch.arange(20),
        right_start=12,
        bos_token_id=None,
        separator_ids=[7],
        local_tokens=8,
    ) is None


def test_cut_overlap_uses_matched_cut_count() -> None:
    assert cut_overlap({1, 2, 3}, {2, 3, 4}) == 2 / 3
