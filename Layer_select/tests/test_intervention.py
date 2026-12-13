import unittest

import torch
from torch import nn

from layer_select.intervention import (
    FullBlockResidualBypass,
    SelfAttentionOutputBypass,
    bypass_full_block,
    bypass_self_attention,
    find_decoder_layers,
    parse_layer_spec,
    resolve_layer_selection,
)


class DummyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Linear(2, 2, bias=False)
        self.mlp = nn.Linear(2, 2, bias=False)

    def forward(self, hidden_states):
        transformed = self.mlp(self.self_attn(hidden_states))
        return transformed, "preserved_auxiliary_output"


class DummyAttention(nn.Module):
    def forward(self, hidden_states):
        return hidden_states * 3.0, "preserved_kv_or_weights"


class DummyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([DummyBlock(), DummyBlock()])


class DummyLinearAttentionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Linear(2, 2, bias=False)
        self.mlp = nn.Linear(2, 2, bias=False)

    def forward(self, hidden_states):
        return hidden_states + self.linear_attn(hidden_states)


class DummyHybridBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DummyLinearAttentionBlock(), DummyBlock()]
        )


class DummyHybridModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = DummyHybridBackbone()


class DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = DummyBackbone()


class InterventionTests(unittest.TestCase):
    def test_bypass_replaces_only_hidden_state(self):
        block = DummyBlock()
        hidden = torch.tensor([[1.0, 2.0]])
        hook = FullBlockResidualBypass(block)
        hook.install()
        try:
            output = block(hidden)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(output[0], hidden))
        self.assertEqual(output[1], "preserved_auxiliary_output")

    def test_layer_discovery(self):
        model = DummyModel()
        layers, path = find_decoder_layers(model)
        self.assertEqual(path, "model.layers")
        self.assertEqual(len(layers), 2)

    def test_hybrid_linear_attention_layer_discovery_and_bypass(self):
        model = DummyHybridModel()
        layers, path = find_decoder_layers(model)
        self.assertEqual(path, "model.layers")
        self.assertTrue(hasattr(layers[0], "linear_attn"))
        hidden = torch.tensor([[1.0, 2.0]])
        with bypass_self_attention(model, 0) as module_name:
            output = layers[0](hidden)
        self.assertEqual(module_name, "model.layers.0.linear_attn")
        self.assertTrue(torch.equal(output, hidden))

    def test_qwen35_style_full_block_keyword_input_bypass(self):
        model = DummyHybridModel()
        layers, _ = find_decoder_layers(model)
        hidden = torch.tensor([[1.0, 2.0]])
        with bypass_full_block(model, 0) as module_name:
            output = layers[0](hidden_states=hidden)
        self.assertEqual(module_name, "model.layers.0")
        self.assertTrue(torch.equal(output, hidden))

    def test_self_attention_bypass_zeros_only_attention_tensor(self):
        attention = DummyAttention()
        hidden = torch.tensor([[1.0, 2.0]])
        hook = SelfAttentionOutputBypass(attention)
        hook.install()
        try:
            output = attention(hidden)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(output[0], torch.zeros_like(hidden)))
        self.assertEqual(output[1], "preserved_kv_or_weights")

    def test_layer_spec(self):
        self.assertEqual(parse_layer_spec("all", 4), [0, 1, 2, 3])
        self.assertEqual(parse_layer_spec("0,2-3", 4), [0, 2, 3])
        with self.assertRaises(ValueError):
            parse_layer_spec("4", 4)

    def test_layer_zero_can_be_excluded(self):
        selected, excluded = resolve_layer_selection("all", "0", 4)
        self.assertEqual(selected, [1, 2, 3])
        self.assertEqual(excluded, [0])


if __name__ == "__main__":
    unittest.main()
