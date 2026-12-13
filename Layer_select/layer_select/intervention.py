from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


KNOWN_LAYER_PATHS = (
    "model.layers",
    "language_model.layers",
    "model.language_model.layers",
    "model.language_model.model.layers",
)


def _get_attribute_path(root: Any, path: str) -> Any:
    value = root
    for name in path.split("."):
        value = getattr(value, name)
    return value


def find_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, str]:
    for path in KNOWN_LAYER_PATHS:
        try:
            candidate = _get_attribute_path(model, path)
        except AttributeError:
            continue
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            first = candidate[0]
            has_token_mixer = hasattr(first, "self_attn") or hasattr(
                first, "linear_attn"
            )
            if has_token_mixer and hasattr(first, "mlp"):
                return candidate, path
    raise RuntimeError(
        "Could not locate Qwen language decoder layers. Tried: "
        + ", ".join(KNOWN_LAYER_PATHS)
    )


class FullBlockResidualBypass:
    """
    Execute a decoder block for cache bookkeeping, but replace its propagated
    hidden state with the block input. Attention/MLP outputs cannot affect any
    downstream layer, exactly implementing h_(l+1) := h_l behaviorally.
    """

    def __init__(self, block: nn.Module) -> None:
        self.block = block
        self._inputs: list[torch.Tensor] = []
        self._pre_handle: Any = None
        self._post_handle: Any = None

    def _capture_input(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        del module
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(hidden_states):
            raise RuntimeError("Decoder block did not receive tensor hidden_states")
        self._inputs.append(hidden_states)

    def _replace_output(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        del module, args, kwargs
        if not self._inputs:
            raise RuntimeError("Full-block bypass lost its captured hidden state")
        hidden_states = self._inputs.pop()
        if torch.is_tensor(output):
            return hidden_states
        if isinstance(output, tuple):
            return (hidden_states,) + output[1:]
        if isinstance(output, list):
            return [hidden_states] + output[1:]
        raise TypeError(f"Unsupported decoder block output type: {type(output)!r}")

    def install(self) -> None:
        if self._pre_handle is not None:
            raise RuntimeError("Bypass hook is already installed")
        self._pre_handle = self.block.register_forward_pre_hook(
            self._capture_input, with_kwargs=True
        )
        self._post_handle = self.block.register_forward_hook(
            self._replace_output, with_kwargs=True
        )

    def remove(self) -> None:
        if self._pre_handle is not None:
            self._pre_handle.remove()
        if self._post_handle is not None:
            self._post_handle.remove()
        self._pre_handle = None
        self._post_handle = None
        self._inputs.clear()


class SelfAttentionOutputBypass:
    """
    Keep the decoder block and its MLP active, but zero the token-mixer
    transformation returned to the residual addition. This covers Qwen2-VL
    self-attention as well as Qwen3.5 full attention and linear attention.
    The mixer still executes so autoregressive cache bookkeeping remains valid.
    """

    def __init__(self, self_attn: nn.Module) -> None:
        self.self_attn = self_attn
        self._handle: Any = None

    @staticmethod
    def _zero_attention_output(
        module: nn.Module, args: tuple[Any, ...], output: Any
    ) -> Any:
        del module, args
        if torch.is_tensor(output):
            return torch.zeros_like(output)
        if isinstance(output, tuple):
            if not output or not torch.is_tensor(output[0]):
                raise TypeError("Token-mixer tuple has no tensor output at index 0")
            return (torch.zeros_like(output[0]),) + output[1:]
        if isinstance(output, list):
            if not output or not torch.is_tensor(output[0]):
                raise TypeError("Token-mixer list has no tensor output at index 0")
            return [torch.zeros_like(output[0])] + output[1:]
        raise TypeError(f"Unsupported token-mixer output type: {type(output)!r}")

    def install(self) -> None:
        if self._handle is not None:
            raise RuntimeError("Token-mixer bypass hook is already installed")
        self._handle = self.self_attn.register_forward_hook(
            self._zero_attention_output
        )

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
        self._handle = None


@contextmanager
def bypass_full_block(model: nn.Module, layer_index: int) -> Iterator[str]:
    layers, layer_path = find_decoder_layers(model)
    if not 0 <= layer_index < len(layers):
        raise IndexError(
            f"Layer {layer_index} is out of range for {len(layers)} decoder layers"
        )
    hook = FullBlockResidualBypass(layers[layer_index])
    hook.install()
    try:
        yield f"{layer_path}.{layer_index}"
    finally:
        hook.remove()


@contextmanager
def bypass_self_attention(model: nn.Module, layer_index: int) -> Iterator[str]:
    layers, layer_path = find_decoder_layers(model)
    if not 0 <= layer_index < len(layers):
        raise IndexError(
            f"Layer {layer_index} is out of range for {len(layers)} decoder layers"
        )
    block = layers[layer_index]
    if hasattr(block, "self_attn"):
        mixer_name = "self_attn"
    elif hasattr(block, "linear_attn"):
        mixer_name = "linear_attn"
    else:
        raise RuntimeError(
            f"Layer {layer_index} has neither self_attn nor linear_attn"
        )
    token_mixer = getattr(block, mixer_name)
    hook = SelfAttentionOutputBypass(token_mixer)
    hook.install()
    try:
        yield f"{layer_path}.{layer_index}.{mixer_name}"
    finally:
        hook.remove()


def parse_layer_spec(spec: str, layer_count: int) -> list[int]:
    if spec.strip().casefold() == "all":
        return list(range(layer_count))

    selected: set[int] = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"Invalid descending layer range: {item}")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(item))
    invalid = sorted(index for index in selected if not 0 <= index < layer_count)
    if invalid:
        raise ValueError(
            f"Layer indexes outside [0, {layer_count - 1}]: {invalid}"
        )
    if not selected:
        raise ValueError("No layers selected")
    return sorted(selected)


def resolve_layer_selection(
    include_spec: str, exclude_spec: str, layer_count: int
) -> tuple[list[int], list[int]]:
    included = parse_layer_spec(include_spec, layer_count)
    excluded = (
        parse_layer_spec(exclude_spec, layer_count)
        if exclude_spec.strip()
        else []
    )
    excluded_set = set(excluded)
    selected = [index for index in included if index not in excluded_set]
    if not selected:
        raise ValueError("All requested layers were removed by --exclude-layers")
    return selected, excluded
