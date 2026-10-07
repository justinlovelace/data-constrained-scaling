"""Validation batches: each held-out document on its own row, truncated to the
sequence length, with labels equal to the input ids (the model shifts them)."""

from typing import Any, Dict, List

import torch
from transformers import PreTrainedTokenizer

from dcscaling.train.packing import pad_batch


class CausalLMCollator:
    """Tokenizes raw documents, each truncated to max_length, and pads them
    into a batch."""

    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        sequences = [self.tokenizer.encode(ex["text"], add_special_tokens=False,
                                           max_length=self.max_length, truncation=True)
                     for ex in examples]
        return pad_batch(sequences, self.tokenizer.pad_token_id or 0)
