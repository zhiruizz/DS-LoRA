# SPDX-License-Identifier: LicenseRef-MITNC-1.1

import math
from collections.abc import Sequence

import torch
from torch import nn


def resolve_ds_lora_depths(cfg):
    mor = cfg.get("mor") or {}
    options = mor.get("ds_lora") or {}
    if not options.get("enabled", False):
        return ()

    recursive = cfg.get("recursive", {})
    if not (mor.get("enable") and mor.get("type") == "expert" and recursive.get("enable")
            and recursive.get("sharing") in ("cycle", "middle_cycle")):
        raise ValueError("DS-LoRA requires expert-choice MoR with cycle or middle_cycle sharing.")
    if cfg.get("gradient_checkpointing", False):
        raise ValueError("The upstream expert-choice path does not support gradient checkpointing.")

    count = recursive.get("num_recursion", 0)
    if type(count) is not int or count < 2:
        raise ValueError("DS-LoRA requires at least two MoR recursion steps.")
    depths = options.get("depths", [-1])
    if not isinstance(depths, Sequence) or not depths:
        raise ValueError("mor.ds_lora.depths must be a nonempty list of depth indices.")
    if any(type(depth) is not int or not -count <= depth < count for depth in depths):
        raise ValueError(f"DS-LoRA depths must be integers between {-count} and {count - 1}.")

    for key, default in (("num_adapters", 2), ("rank", 2), ("gate_hidden_size", 32)):
        value = options.get(key, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"mor.ds_lora.{key} must be a positive integer.")
    for key, default in (("alpha", 1.0), ("temperature", 1.2), ("usage_coeff", 0.01)):
        value = options.get(key, default)
        if not math.isfinite(value) or value < 0 or (key != "usage_coeff" and value == 0):
            raise ValueError(f"Invalid mor.ds_lora.{key}: {value}")
    if not 0 <= options.get("usage_target", 0.10) <= 1:
        raise ValueError("mor.ds_lora.usage_target must be between 0 and 1.")

    return tuple(sorted({depth % count for depth in depths}))


class LowRankAdapter(nn.Module):
    def __init__(self, hidden_size, rank, alpha):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.scale = alpha / rank
        nn.init.normal_(self.down.weight, std=1e-3)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden_states):
        return self.up(self.down(hidden_states)) * self.scale


class DepthSelectiveLoRA(nn.Module):
    def __init__(self, config, options):
        super().__init__()
        num_adapters = options.get("num_adapters", 2)
        rank = options.get("rank", 2)
        alpha = options.get("alpha", 1.0)
        self.temperature = options.get("temperature", 1.2)
        self.usage_target = options.get("usage_target", 0.10)
        self.usage_coeff = options.get("usage_coeff", 0.01)
        gate_hidden_size = options.get("gate_hidden_size", 32)
        self.gate = nn.Sequential(
            nn.Linear(config.hidden_size, gate_hidden_size),
            nn.SiLU(),
            nn.Linear(gate_hidden_size, num_adapters + 1),
        )
        for projection in (self.gate[0], self.gate[2]):
            nn.init.normal_(projection.weight, std=config.initializer_range)
            nn.init.zeros_(projection.bias)
        self.adapters = nn.ModuleList(
            LowRankAdapter(config.hidden_size, rank, alpha) for _ in range(num_adapters)
        )

    def forward(self, ffn_input, ffn_output, valid_tokens=None, selected_tokens=None):
        # With shared KV, the FFN sees all tokens. Route only the MoR-selected subset.
        batch, length, hidden_size = ffn_input.shape
        if selected_tokens is None:
            candidates = ffn_input.flatten(0, 1)
        else:
            candidates = ffn_input.gather(1, selected_tokens.expand(-1, -1, hidden_size)).flatten(0, 1)
            offsets = torch.arange(batch, device=ffn_input.device).unsqueeze(1) * length
            output_rows = (offsets + selected_tokens.squeeze(-1)).flatten()

        if valid_tokens is None:
            valid = torch.ones(candidates.shape[0], dtype=torch.bool, device=ffn_input.device)
        else:
            valid = valid_tokens.flatten().to(torch.bool)

        probabilities = (self.gate(candidates).float() / self.temperature).softmax(dim=-1)
        routes = probabilities.argmax(dim=-1)
        output = ffn_output.flatten(0, 1)
        adapter_rows = []
        adapter_deltas = []
        for index, adapter in enumerate(self.adapters, start=1):
            rows = ((routes == index) & valid).nonzero(as_tuple=True)[0]
            delta = adapter(candidates.index_select(0, rows))
            if self.training:
                # Unit weight in the forward pass, selected probability gradient in backward.
                score = probabilities.index_select(0, rows)[:, index]
                delta = delta * (1 + (score - score.detach())).to(delta.dtype).unsqueeze(1)
            adapter_rows.append(rows if selected_tokens is None else output_rows.index_select(0, rows))
            adapter_deltas.append(delta.to(output.dtype))

        # Empty expert batches keep every parameter in the backward graph under DDP.
        output = output.index_add(0, torch.cat(adapter_rows), torch.cat(adapter_deltas))
        valid_count = valid.sum().clamp_min(1)
        hard_usage = ((routes != 0) & valid).sum(dtype=torch.float32) / valid_count
        soft_usage = (probabilities[:, 1:].sum(dim=-1) * valid).sum() / valid_count
        # Measure the hard usage in forward and backpropagate through the soft estimate.
        usage = hard_usage + (soft_usage - soft_usage.detach())
        usage_loss = (usage - self.usage_target).square() * valid.any() * self.usage_coeff
        if not self.training:
            usage_loss = usage_loss.detach()
        return output.reshape_as(ffn_output), (usage_loss, hard_usage)
