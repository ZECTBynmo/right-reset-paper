from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from right_reset_atomizer.hidden import HFHiddenBackend, model_num_hidden_layers


class BaseTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.Identity()
        self.called = 0

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        output_hidden_states: bool,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states, use_cache
        self.called += 1
        positions = (
            torch.arange(input_ids.size(1), device=input_ids.device)
            .unsqueeze(0)
            .expand_as(input_ids)
            if position_ids is None
            else position_ids
        )
        embedded = torch.stack([input_ids.float(), positions.float()], dim=-1)
        final = self.norm(embedded + 1.0)
        return SimpleNamespace(hidden_states=(embedded, final))


class CausalLMWithFailingHead(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = BaseTransformer()

    @property
    def base_model(self) -> torch.nn.Module:
        return self.model

    def forward(self, **_kwargs: object) -> None:
        raise AssertionError("the causal LM head should not be called")


class MultimodalWrapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = BaseTransformer()
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42))

    @property
    def base_model(self) -> torch.nn.Module:
        return self.model


def backend() -> HFHiddenBackend:
    return HFHiddenBackend(
        model=CausalLMWithFailingHead(),
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1),
        device=torch.device("cpu"),
    )


def test_hidden_extraction_uses_base_transformer_and_forwards_positions() -> None:
    instance = backend()
    ids = torch.tensor([[4, 5, 6]])
    positions = torch.tensor([[10, 11, 12]])
    hidden = instance.hidden_for_ids(ids, layer=-1, position_ids=positions)
    assert hidden.shape == (1, 3, 2)
    assert hidden[0, :, 1].tolist() == [11.0, 12.0, 13.0]
    assert instance.model.model.called == 1


def test_final_norm_hook_uses_base_transformer() -> None:
    instance = backend()
    hidden = instance.hidden_for_ids(torch.tensor([4, 5]), layer=-1, final_norm_hook=True)
    assert hidden.shape == (1, 2, 2)
    assert instance.model.model.called == 1


@pytest.mark.parametrize("argument", ["attention_mask", "position_ids"])
def test_hidden_extraction_rejects_mismatched_auxiliary_shapes(argument: str) -> None:
    instance = backend()
    kwargs = {argument: torch.ones(1, 2, dtype=torch.long)}
    with pytest.raises(ValueError, match=argument):
        instance.hidden_for_ids(torch.ones(1, 3, dtype=torch.long), layer=-1, **kwargs)


def test_final_norm_hook_rejects_explicit_layer() -> None:
    instance = backend()
    with pytest.raises(ValueError, match="layer must be -1"):
        instance.hidden_for_ids(torch.tensor([4, 5]), layer=0, final_norm_hook=True)


def test_multimodal_wrapper_resolves_text_backbone_and_depth() -> None:
    model = MultimodalWrapper()
    instance = HFHiddenBackend(
        model=model,
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1),
        device=torch.device("cpu"),
    )
    assert instance.hidden_model is model.model.language_model
    assert model_num_hidden_layers(model) == 42
