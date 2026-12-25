# SPDX-License-Identifier: LicenseRef-MITNC-1.1

import unittest
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from transformers import LlamaConfig, set_seed

from model.mor_model.ds_lora import DepthSelectiveLoRA, resolve_ds_lora_depths
from model.mor_model.modeling_llama import MoRLlamaForCausalLM
from model.sharing_strategy import SHARING_STRATEGY


def tiny_mor_config(enabled, sharing="middle_cycle", depths=(-1,), kv_sharing=False):
    return OmegaConf.create({
        "precision": "fp32",
        "recursive": {"enable": True, "num_recursion": 3, "sharing": sharing,
                      "ln_share": True, "initialization": "random"},
        "kv_sharing": {"enable": kv_sharing, "sharing": sharing, "num_recursion": 3, "update_cache": False},
        "mor": {
            "enable": True, "type": "expert", "rand_router": False, "router_type": "linear",
            "capacity": "1.0,0.67,0.34", "temp": 1.0,
            "expert": {"cap_warmup_step": 0, "router_func": "sigmoid", "alpha": 0.1,
                       "sampling": "aux_loss", "gating": "weighted"},
            "ds_lora": {"enabled": enabled, "depths": list(depths)},
        },
    })


def build_model(cfg):
    set_seed(42)
    config = LlamaConfig(
        vocab_size=32, hidden_size=24, intermediate_size=48,
        num_hidden_layers=8 if cfg.recursive.sharing == "middle_cycle" else 6,
        num_attention_heads=4, num_key_value_heads=2, use_cache=False,
    )
    config._attn_implementation = "eager"
    model, _ = SHARING_STRATEGY["smollm"](cfg, MoRLlamaForCausalLM(config))
    if cfg.kv_sharing.enable:
        model.set_kv_sharing_config(cfg)
    model.transform_layer_to_mor_expert(cfg)
    return model


class DepthSelectiveLoRATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_depth_validation(self):
        cfg = tiny_mor_config(True, depths=(0, -1, 2))
        self.assertEqual(resolve_ds_lora_depths(cfg), (0, 2))
        cfg.mor.ds_lora.depths = [3]
        with self.assertRaises(ValueError):
            resolve_ds_lora_depths(cfg)
        cfg.mor.ds_lora.depths = [-1]
        cfg.mor.type = "token"
        with self.assertRaises(ValueError):
            resolve_ds_lora_depths(cfg)
        cfg.mor.ds_lora.enabled = False
        self.assertEqual(resolve_ds_lora_depths(cfg), ())

    def test_top_one_scatter_matches_toy_reference(self):
        adapter = DepthSelectiveLoRA(SimpleNamespace(hidden_size=2, initializer_range=0.02), {
            "rank": 1, "alpha": 1.0, "temperature": 1.0, "usage_target": 0.10, "usage_coeff": 0.01,
            "gate_hidden_size": 2,
        })
        with torch.no_grad():
            adapter.gate[0].weight.copy_(torch.eye(2))
            adapter.gate[-1].weight.copy_(torch.tensor([[0., 0.], [1., 0.], [0., 1.]]))
            for expert in adapter.adapters:
                expert.down.weight.fill_(1)
            adapter.adapters[0].up.weight.fill_(1)
            adapter.adapters[1].up.weight.fill_(2)

        states = torch.tensor([[[2., 0.], [0., 3.], [-2., -3.], [7., 0.]],
                               [[0., 3.], [2., 0.], [0., 7.], [-2., -3.]]])
        base = torch.ones_like(states)
        selected = torch.tensor([[[0], [1], [2]], [[0], [2], [3]]])
        valid = torch.tensor([[True, True, True], [True, False, True]])
        expected = base.clone()
        expected[0, 0] += 2
        expected[0, 1] += 6
        expected[1, 0] += 6

        result, (loss, usage) = adapter(states, base, valid, selected)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        self.assertAlmostEqual(usage.item(), 3 / 5)
        self.assertAlmostEqual(loss.item(), 0.01 * (0.6 - 0.1) ** 2)
        loss.backward()
        self.assertGreater(adapter.gate[0].weight.grad.abs().sum().item(), 0)

        adapter.eval()
        result, _ = adapter(states, base, valid, selected)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_no_valid_tokens_and_unused_expert_backward(self):
        adapter = DepthSelectiveLoRA(SimpleNamespace(hidden_size=4, initializer_range=0.02), {})
        states = torch.ones(2, 2, 4)
        result, (loss, usage) = adapter(states, states, torch.zeros(2, 2, dtype=torch.bool))
        torch.testing.assert_close(result, states)
        self.assertEqual(loss.item(), 0)
        self.assertEqual(usage.item(), 0)
        (result.sum() + loss).backward()
        for parameter in adapter.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.count_nonzero().item(), 0)

    def test_matched_mor_logits_gradients_and_checkpoint(self):
        for sharing, use_shared_kv, depths in (
            ("middle_cycle", False, (-1,)), ("cycle", True, (1, -1)),
        ):
            with self.subTest(sharing=sharing, shared_kv=use_shared_kv):
                cfg = tiny_mor_config(True, sharing, depths, use_shared_kv)
                baseline = build_model(tiny_mor_config(False, sharing, kv_sharing=use_shared_kv))
                model = build_model(cfg)
                inputs = torch.arange(24).reshape(2, 12) % 32
                mask = torch.ones_like(inputs)
                mask[:, -1] = 0
                labels = inputs.masked_fill(mask == 0, -100)
                layers = [layer for layer in model.model.layers if hasattr(layer, "ds_lora")]
                actual_depths = [i for i, layer in enumerate(layers) if layer.ds_lora is not None]
                self.assertEqual(actual_depths, list(resolve_ds_lora_depths(cfg)))
                self.assertIs(layers[0].block[-1].mlp.up_proj.weight, layers[-1].block[-1].mlp.up_proj.weight)

                for name, value in baseline.state_dict().items():
                    torch.testing.assert_close(value, model.state_dict()[name], atol=0, rtol=0,
                                               msg=f"Shared parameter differs: {name}")
                plain = baseline(input_ids=inputs, attention_mask=mask, labels=labels)
                augmented = model(input_ids=inputs, attention_mask=mask, labels=labels)
                self.assertNotIn("ds_lora_loss", plain)
                torch.testing.assert_close(plain.logits, augmented.logits, atol=0, rtol=0)
                self.assertEqual(augmented.ds_lora_usage.shape, (len(actual_depths),))

                adapters = [layers[i].ds_lora for i in actual_depths]
                with torch.no_grad():
                    for adapter in adapters:
                        adapter.gate[-1].bias.copy_(torch.tensor([-1., 1., -1.]))
                augmented = model(input_ids=inputs, attention_mask=mask, labels=labels)
                (augmented.loss + augmented.ds_lora_loss).backward()
                for adapter in adapters:
                    self.assertGreater(adapter.gate[0].weight.grad.abs().sum().item(), 0)
                    self.assertGreater(adapter.adapters[0].up.weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.model.embed_tokens.weight.grad.abs().sum().item(), 0)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
                optimizer.step()

                model.eval()
                reloaded = build_model(cfg).eval()
                reloaded.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    expected = model(input_ids=inputs, labels=labels)
                    actual = reloaded(input_ids=inputs, labels=labels)
                torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
                torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
