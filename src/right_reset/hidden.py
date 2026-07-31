from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def choose_device(value: str = "auto") -> torch.device:
    requested = str(value)
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def dtype_from_name(value: str) -> torch.dtype | None:
    name = str(value)
    if name == "auto":
        return None
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {value}")


def _get_nested_attr(root: Any, path: str) -> Any | None:
    cursor = root
    for part in path.split("."):
        cursor = getattr(cursor, part, None)
        if cursor is None:
            return None
    return cursor


def find_final_norm_module(model: torch.nn.Module) -> torch.nn.Module:
    candidates = [
        "model.norm",
        "model.language_model.norm",
        "language_model.norm",
        "transformer.ln_f",
        "gpt_neox.final_layer_norm",
        "model.decoder.final_layer_norm",
        "model.final_layernorm",
        "model.final_norm",
    ]
    for path in candidates:
        module = _get_nested_attr(model, path)
        if isinstance(module, torch.nn.Module):
            return module
    raise ValueError(
        "could not locate a final normalization module for --final-norm-hook"
    )


def model_num_hidden_layers(model: torch.nn.Module) -> int:
    """Return the decoder depth for plain or multimodal causal-LM wrappers."""

    config = getattr(model, "config", None)
    for candidate in (config, getattr(config, "text_config", None)):
        layers = getattr(candidate, "num_hidden_layers", None)
        if layers is not None:
            return int(layers)
    raise ValueError("model configuration does not expose a text decoder layer count")


@dataclass
class HFHiddenBackend:
    model: torch.nn.Module
    tokenizer: Any
    device: torch.device
    model_name: str = ""
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    requested_dtype: str = "auto"

    @classmethod
    def load(
        cls,
        model_name: str,
        *,
        revision: str | None = None,
        tokenizer_revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> HFHiddenBackend:
        target_device = choose_device(device)
        torch_dtype = dtype_from_name(dtype)
        tokenizer_rev = (
            tokenizer_revision if tokenizer_revision is not None else revision
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=tokenizer_rev,
            local_files_only=bool(local_files_only),
            trust_remote_code=bool(trust_remote_code),
        )
        kwargs: dict[str, Any] = {
            "revision": revision,
            "local_files_only": bool(local_files_only),
            "trust_remote_code": bool(trust_remote_code),
        }
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.to(target_device)
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=target_device,
            model_name=str(model_name),
            model_revision=revision,
            tokenizer_revision=tokenizer_rev,
            requested_dtype=str(dtype),
        )

    @property
    def pad_token_id(self) -> int:
        if self.tokenizer.pad_token_id is not None:
            return int(self.tokenizer.pad_token_id)
        if self.tokenizer.eos_token_id is not None:
            return int(self.tokenizer.eos_token_id)
        return 0

    def tokenize(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        return encoded["input_ids"][0].to(dtype=torch.long)

    def decode(self, token_ids: torch.Tensor) -> str:
        return self.tokenizer.decode(token_ids.tolist(), skip_special_tokens=False)

    @property
    def model_dtype(self) -> str:
        try:
            return str(next(self.model.parameters()).dtype).removeprefix("torch.")
        except StopIteration:
            return "unknown"

    @property
    def hidden_model(self) -> torch.nn.Module:
        """Return the base transformer so hidden extraction skips the LM head."""

        language_model = _get_nested_attr(self.model, "model.language_model")
        if isinstance(language_model, torch.nn.Module):
            return language_model
        candidate = getattr(self.model, "base_model", None)
        return candidate if isinstance(candidate, torch.nn.Module) else self.model

    @torch.no_grad()
    def hidden_for_ids(
        self,
        input_ids: torch.Tensor,
        *,
        layer: int,
        final_norm_hook: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [tokens] or [batch, tokens]")

        ids = input_ids.to(device=self.device, dtype=torch.long)
        mask = (
            None
            if attention_mask is None
            else attention_mask.to(device=self.device, dtype=torch.long)
        )
        positions = (
            None
            if position_ids is None
            else position_ids.to(device=self.device, dtype=torch.long)
        )
        if mask is not None and tuple(mask.shape) != tuple(ids.shape):
            raise ValueError("attention_mask must match input_ids shape")
        if positions is not None and tuple(positions.shape) != tuple(ids.shape):
            raise ValueError("position_ids must match input_ids shape")

        if bool(final_norm_hook):
            if int(layer) != -1:
                raise ValueError("layer must be -1 when final_norm_hook is enabled")
            captured: dict[str, torch.Tensor] = {}
            norm = find_final_norm_module(self.model)

            def capture(
                _module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any
            ) -> None:
                if not isinstance(output, torch.Tensor):
                    raise TypeError(
                        "final normalization module did not return a tensor"
                    )
                captured["hidden"] = output.detach()

            handle = norm.register_forward_hook(capture)
            try:
                self.hidden_model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    output_hidden_states=False,
                    use_cache=False,
                )
            finally:
                handle.remove()
            hidden = captured.get("hidden")
            if hidden is None:
                raise RuntimeError("final norm hook did not capture hidden states")
            return hidden.detach().cpu().to(dtype=torch.float32)

        output = self.hidden_model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = getattr(output, "hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("model did not return hidden_states")
        states = tuple(hidden_states)
        index = int(layer)
        if index < 0:
            index += len(states)
        if index < 0 or index >= len(states):
            raise ValueError(f"layer {layer} is outside {len(states)} hidden states")
        return states[index].detach().cpu().to(dtype=torch.float32)
