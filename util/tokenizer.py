# Modified for the DS-LoRA integration.

import os

from transformers import AutoTokenizer

if "wandb_mode" not in os.environ:
    local_files_only = True
else:
    local_files_only = os.environ["WANDB_MODE"] == "offline"

TOKENIZERS = {
    "smollm": "HuggingFaceTB/SmolLM-135M",
    "smollm2": "HuggingFaceTB/SmolLM2-135M",
}


def load_tokenizer_from_config(cfg):
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.get("tokenizer_name_or_path") or TOKENIZERS[cfg.tokenizer],
        local_files_only=cfg.get("local_files_only", local_files_only),
    )
    if tokenizer.pad_token is None:
        if cfg.tokenizer in ["smollm", "smollm2"]:
            # '<|endoftext|>'
            tokenizer.pad_token_id = 0
        else:
            raise ValueError(f"Tokenizer {cfg.tokenizer} does not have a pad token, please specify one in the config")
    return tokenizer