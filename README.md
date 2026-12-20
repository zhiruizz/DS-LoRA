# Depth-Selective LoRA on Mixture-of-Recursions

DS-LoRA adds sparsely routed low-rank updates to selected recursion depths in
Mixture-of-Recursions (MoR). This implementation is based on the official MoR
release by Bae et al. and is intended for new comparisons and extensions.
[DS-LoRA paper](https://doi.org/10.1016/j.eswa.2026.132390) |
[MoR source at the upstream revision](https://github.com/raymin0223/mixture_of_recursions/tree/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6)

**Paper training code.** The published DS-LoRA results were produced with the
authors' earlier, independent MoR implementation. That training code is preserved
on [`archive/original-implementation`](https://github.com/zhiruizz/DS-LoRA/tree/archive/original-implementation)
at commit `6f0ae29`. This branch is a later integration with the official MoR
codebase and uses its backbone, routing, and training pipeline.

## How it works

Each selected recursion depth has its own gate and adapters. The gate takes the
normalized post-attention residual at the last decoder block of that recursion.
A SiLU MLP produces `K+1` logits per MoR-selected token. Top-1 route 0 uses the
shared FFN alone. Other routes add a single adapter in parallel with the shared
FFN, with update `(alpha / rank) * B_k(A_k(x))`. The up-projection starts at
zero, so the augmented model starts with the same logits as the matched MoR
baseline. The backbone, MoR routers, and DS-LoRA modules are trained jointly.

The usage penalty is the squared difference between the **hard** fraction of
eligible tokens that pick an adapter and a target. The backward pass uses the
mean non-skip softmax probability as a straight-through gradient for that
fraction. A selected route also gets a straight-through language-model gradient
from its probability, with unit adapter weight in the forward pass. These are
training choices for the upstream port. The target is a regularizer. Gate evaluation
and sparse adapter execution add work, so compare measured throughput or FLOPs
separately from matched training tokens.

## Compare MoR and DS-LoRA

Use Python 3.11 or 3.12. Install a PyTorch 2.7 build for your platform and the
dependencies for the plain PyTorch training and validation path.

```bash
python -m pip install "torch==2.7.1" "transformers==4.52.4" "accelerate==1.7.0" \
  "datasets==3.6.0" hydra-core boto3 smart_open
```

From the repository root, use the same [configuration](conf/pretrain/ds_lora.yaml)
for both runs. Fresh run names keep checkpoints separate. The configuration uses
the raw WikiText-103 train split, a SmolLM tokenizer and model configuration, and
random weights. It uses eager attention and FP32 by default.

```bash
python pretrain.py --config-name ds_lora name=mor_baseline mor.ds_lora.enabled=false
python pretrain.py --config-name ds_lora name=ds_lora_final_depth
```

Evaluate their final checkpoints on the WikiText-103 validation split. The
evaluator reads the resolved configuration stored alongside each checkpoint and
reports next-token loss and perplexity over the same fixed-length blocks. Use
`--sample_number` to set the evaluation limit (500 blocks by default).

```bash
python evaluate_fineweb_test.py --dataset wikitext103_validation \
  --exp_names mor_baseline ds_lora_final_depth
```

For evaluation with a local copy of the official split, pass
`--validation_file PATH_TO_PARQUET`.
[WikiText-103 validation parquet](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet)

Keep the seed, data, tokenization, sequence length, training steps, effective
batch size, and MoR settings fixed. The training log reports LM loss, the weighted
`ds_lora_usage_loss`, and the hard adapter fraction as `ds_lora_usage_depth_<depth>`,
averaged over microbatches and workers.

| Hydra setting | Default | Meaning |
| --- | --- | --- |
| `mor.ds_lora.enabled` | `true` | Set to `false` for the upstream MoR baseline |
| `mor.ds_lora.depths` | `[-1]` | Zero-based recursion depths. Negative indices count back from the final recursion |
| `mor.ds_lora.num_adapters` | `2` | Number of available adapters per configured depth |
| `mor.ds_lora.rank` | `2` | Rank of each adapter |
| `mor.ds_lora.gate_hidden_size` | `32` | DS-LoRA gate MLP width |
| `mor.ds_lora.alpha` | `1.0` | Low-rank scaling numerator |
| `mor.ds_lora.temperature` | `1.2` | Gate softmax temperature |
| `mor.ds_lora.usage_target` | `0.10` | Target adapter fraction among eligible tokens |
| `mor.ds_lora.usage_coeff` | `0.01` | Usage penalty weight |

For a single-adapter ablation, pass `mor.ds_lora.num_adapters=1`. For the last
two recursions, pass `'mor.ds_lora.depths=[-2,-1]'`. DS-LoRA supports the
expert-choice path with `cycle` and `middle_cycle` sharing. The example runs
with gradient checkpointing and KV sharing disabled. For the upstream
distributed launch recipes and baseline presets, see the
[MoR documentation](https://github.com/raymin0223/mixture_of_recursions/blob/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6/README.md).

Run the CPU regression tests with `python -m unittest discover -s tests -v`.
They cover baseline equivalence at initialization, sparse dispatch, the usage
gradient, empty routes, and a checkpoint round trip.

## Citation

Please cite DS-LoRA and the upstream MoR paper when using this implementation.

```bibtex
@article{zhu2026dslora,
  author  = {Zhirui Zhu and Li Feng and Qinglin Zhao},
  title   = {Depth-selective {LoRA}: Augmenting Mixture-of-Recursions with Sparse Low-Rank Adaptation},
  journal = {Expert Systems with Applications},
  volume  = {322},
  pages   = {132390},
  year    = {2026},
  doi     = {10.1016/j.eswa.2026.132390}
}

@inproceedings{bae2025mixtureofrecursions,
  author    = {Sangmin Bae and Yujin Kim and Reza Bayat and Sungnyun Kim and Jiyoun Ha and
               Tal Schuster and Adam Fisch and Hrayr Harutyunyan and Ziwei Ji and
               Aaron C. Courville and Se-Young Yun},
  title     = {Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  pages     = {96572--96617},
  year      = {2025},
  doi       = {10.52202/085713-3229}
}

@misc{hu2021lora,
  author        = {Edward J. Hu and Yelong Shen and Phillip Wallis and Zeyuan Allen-Zhu and
                   Yuanzhi Li and Shean Wang and Lu Wang and Weizhu Chen},
  title         = {{LoRA}: Low-Rank Adaptation of Large Language Models},
  year          = {2021},
  eprint        = {2106.09685},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## Licensing

The MoR code is distributed under [Apache-2.0](LICENSE), with third-party
notices retained, including [lm-evaluation-harness](lm_eval/LICENSE.md).
The standalone DS-LoRA adapter and tests carry the project's [MITNC-1.0 license](LICENSE-MITNC).
