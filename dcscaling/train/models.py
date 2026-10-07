"""Randomly initialized Llama-2-style models at the paper's sizes.

The architecture (RoPE, SwiGLU, RMSNorm, untied embeddings) comes from the
Llama-2-7b config; only the width, depth, head count and MLP width change.
"""

import importlib.util

import torch
from transformers import AutoConfig, AutoModelForCausalLM


def _cfg(hidden, layers, heads, ffn):
    return {"hidden_size": hidden, "num_hidden_layers": layers,
            "num_attention_heads": heads, "intermediate_size": ffn}


# name -> size. Head dimension is hidden_size / num_attention_heads (64 for the
# 280m model and below, 128 above). Parameter counts are in
# dcscaling.constants.MODEL_PARAMS.
MODEL_CONFIGS = {
    # The scaling sweep
    "15m": _cfg(192, 6, 3, 768),
    "25m": _cfg(256, 8, 4, 1024),
    "35m": _cfg(320, 9, 5, 1280),
    "50m": _cfg(384, 10, 6, 1536),
    "125m": _cfg(768, 12, 12, 2048),
    "250m": _cfg(1024, 14, 16, 2816),
    "500m": _cfg(1280, 20, 10, 3584),
    "750m": _cfg(1536, 24, 12, 4096),
    "1b": _cfg(1792, 26, 14, 4864),
    # Held-out prescriptive validation only
    "280m": _cfg(1024, 17, 16, 2816),
    "350m": _cfg(1024, 24, 8, 2816),
    "390m": _cfg(1152, 20, 9, 3072),
    "550m": _cfg(1280, 23, 10, 3584),
    "700m": _cfg(1408, 24, 11, 4096),
    "830m": _cfg(1536, 26, 12, 4096),
    "950m": _cfg(1536, 30, 12, 4096),
    "2.2b": _cfg(2304, 32, 18, 6144),
    "2.5b": _cfg(2560, 30, 20, 6912),
    "3b": _cfg(2688, 32, 21, 6912),
    "5b": _cfg(3328, 36, 26, 8960),
}


# Attention implementations. The paper's runs used PyTorch's SDPA (the default);
# the flash-attn package's FlashAttention-2 computes the same exact attention
# and matches it to bf16 rounding.
ATTENTION = ("sdpa", "flash_attention_2")


def check_attention(attention: str) -> str:
    """Return ``attention`` if it can run here; raise rather than fall back."""
    if attention not in ATTENTION:
        raise ValueError(f"Unknown attention {attention!r}; expected one of {ATTENTION}")
    if attention == "flash_attention_2" and not (
            torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None):
        raise RuntimeError(
            "--attention flash_attention_2 needs a CUDA GPU and the flash-attn package "
            "(pip install flash-attn). The default, --attention sdpa, needs neither.")
    return attention


def create_model_from_scratch(
    tokenizer,
    model_size: str = "125m",
    base_model: str = "meta-llama/Llama-2-7b-hf",
    attention: str = "sdpa",
):
    """
    Create a randomly initialized Llama-style model.

    Uses the Llama-2 config as a base but adjusts size.

    Args:
        tokenizer: Tokenizer (used to set vocab size)
        model_size: A key of MODEL_CONFIGS
        base_model: Base model name for architecture config
        attention: One of ATTENTION

    Returns:
        Randomly initialized model
    """
    # Get config
    config = AutoConfig.from_pretrained(base_model)

    # Adjust for our model size. Fail on an unknown size rather than falling
    # back: silently training a 125m model because --model_size was misspelled
    # is far worse than stopping.
    if model_size not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_size {model_size!r}. Available: "
            f"{sorted(MODEL_CONFIGS)}"
        )
    size_config = MODEL_CONFIGS[model_size]

    for key, value in size_config.items():
        setattr(config, key, value)

    # Derive head_dim from hidden_size / num_attention_heads
    if config.hidden_size % config.num_attention_heads != 0:
        raise ValueError(
            f"Hidden size {config.hidden_size} must be divisible by "
            f"num_attention_heads {config.num_attention_heads}"
        )
    head_dim = config.hidden_size // config.num_attention_heads
    if hasattr(config, "head_dim"):
        config.head_dim = head_dim

    # Multi-head attention: one key/value head per query head
    config.num_key_value_heads = config.num_attention_heads

    # Force float32 for stability
    config.dtype = "float32"

    # Match the tokenizer, including any reserved slots
    config.vocab_size = len(tokenizer)

    model = AutoModelForCausalLM.from_config(
        config, attn_implementation=check_attention(attention))

    # Initialize weights properly
    model.apply(model._init_weights)

    return model