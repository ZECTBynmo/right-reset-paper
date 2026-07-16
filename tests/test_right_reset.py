from __future__ import annotations

import pytest
import torch

from right_reset_atomizer.right_reset import RightResetConfig, right_reset_boundary_strengths


class DeterministicBackend:
    device = torch.device("cpu")
    pad_token_id = 0

    def hidden_for_ids(
        self,
        input_ids: torch.Tensor,
        *,
        layer: int,
        final_norm_hook: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, final_norm_hook
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask
        positions = (
            torch.arange(ids.size(1), dtype=torch.long).unsqueeze(0).expand_as(ids)
            if position_ids is None
            else position_ids
        )
        values = ids.float()
        cumulative = torch.cumsum(values * mask, dim=1)
        counts = torch.cumsum(mask, dim=1).clamp_min(1)
        context_mean = cumulative / counts
        return torch.stack([values, positions.float() + 1.0, context_mean], dim=-1)


class ContextFreeBackend(DeterministicBackend):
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


class NonFiniteBackend(ContextFreeBackend):
    def hidden_for_ids(
        self,
        input_ids: torch.Tensor,
        *,
        layer: int,
        final_norm_hook: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = super().hidden_for_ids(
            input_ids,
            layer=layer,
            final_norm_hook=final_norm_hook,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        hidden[0, min(1, hidden.size(1) - 1), 0] = float("nan")
        return hidden


def full_hidden(backend: DeterministicBackend, ids: torch.Tensor) -> torch.Tensor:
    return backend.hidden_for_ids(ids, layer=-1)[0]


def test_context_free_hidden_states_have_unit_similarity() -> None:
    backend = ContextFreeBackend()
    ids = torch.arange(1, 7)
    scores = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden(backend, ids),
        config=RightResetConfig(reset_window_tokens=3, reset_skip_first=1),
    )
    assert scores.reset_similarity[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert scores.reset_similarity[3:] == [None, None]


def test_scoring_is_invariant_to_batch_size() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 9)
    outputs = []
    for batch_size in (1, 2, 16):
        outputs.append(
            right_reset_boundary_strengths(
                backend=backend,
                input_ids=ids,
                full_hidden=full_hidden(backend, ids),
                config=RightResetConfig(
                    reset_window_tokens=3,
                    reset_skip_first=1,
                    reset_batch_size=batch_size,
                ),
            )
        )
    assert outputs[0].reset_similarity == pytest.approx(outputs[1].reset_similarity)
    assert outputs[0].reset_similarity == pytest.approx(outputs[2].reset_similarity)


def test_full_window_mode_marks_tail_boundaries_invalid() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7)
    scores = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden(backend, ids),
        config=RightResetConfig(reset_window_tokens=3, reset_skip_first=1),
    )
    assert scores.right_window_tokens == [3, 3, 3, 2, 1]
    assert scores.scored_positions == [2, 2, 2, 0, 0]
    assert scores.valid == [True, True, True, False, False]
    assert scores.reset_similarity[-2:] == [None, None]


def test_ineligible_boundaries_are_not_scored() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7)
    scores = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden(backend, ids),
        config=RightResetConfig(reset_window_tokens=3, reset_skip_first=1),
        eligible_boundaries=(True, False, True, False, False),
    )
    assert scores.valid == [True, False, True, False, False]
    assert scores.scored_positions == [2, 0, 2, 0, 0]


def test_eligible_boundary_mask_length_is_validated() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7)
    with pytest.raises(ValueError, match="eligible_boundaries"):
        right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=full_hidden(backend, ids),
            config=RightResetConfig(reset_window_tokens=3),
            eligible_boundaries=(True,),
        )


def test_partial_window_mode_reports_effective_comparison_count() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7)
    scores = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full_hidden(backend, ids),
        config=RightResetConfig(
            reset_window_tokens=3,
            reset_skip_first=1,
            require_full_window=False,
        ),
    )
    assert scores.scored_positions == [2, 2, 2, 1, 0]
    assert scores.valid == [True, True, True, True, False]


def test_preserved_positions_remove_position_shift_from_score() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7)
    full = full_hidden(backend, ids)
    preserved = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full,
        config=RightResetConfig(
            reset_window_tokens=3,
            reset_skip_first=0,
            position_mode="preserve",
        ),
    )
    reindexed = right_reset_boundary_strengths(
        backend=backend,
        input_ids=ids,
        full_hidden=full,
        config=RightResetConfig(
            reset_window_tokens=3,
            reset_skip_first=0,
            position_mode="reindex",
        ),
    )
    assert preserved.reset_similarity[0] > reindexed.reset_similarity[0]


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (RightResetConfig(reset_window_tokens=0), "reset_window_tokens"),
        (RightResetConfig(reset_window_tokens=2, reset_skip_first=2), "reset_skip_first"),
        (RightResetConfig(reset_skip_first=-1), "reset_skip_first"),
        (RightResetConfig(reset_batch_size=0), "reset_batch_size"),
        (RightResetConfig(position_mode="unknown"), "position_mode"),
        (RightResetConfig(layer=2, final_norm_hook=True), "layer must be -1"),
    ],
)
def test_invalid_scoring_configuration_is_rejected(
    config: RightResetConfig, message: str
) -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 5)
    with pytest.raises(ValueError, match=message):
        right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=full_hidden(backend, ids),
            config=config,
        )


def test_batched_input_is_not_silently_flattened() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 7).reshape(2, 3)
    with pytest.raises(ValueError, match="input_ids"):
        right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=torch.zeros(6, 3),
            config=RightResetConfig(),
        )


def test_non_finite_hidden_states_are_rejected() -> None:
    backend = DeterministicBackend()
    ids = torch.arange(1, 5)
    full = full_hidden(backend, ids)
    full[1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=full,
            config=RightResetConfig(),
        )


def test_non_finite_reset_hidden_states_are_rejected() -> None:
    clean_backend = ContextFreeBackend()
    backend = NonFiniteBackend()
    ids = torch.arange(1, 7)
    with pytest.raises(ValueError, match="reset hidden states contain non-finite"):
        right_reset_boundary_strengths(
            backend=backend,
            input_ids=ids,
            full_hidden=full_hidden(clean_backend, ids),
            config=RightResetConfig(reset_window_tokens=3),
        )
