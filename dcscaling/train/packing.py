"""
Sequence packing for training.

Documents are tokenized, joined with EOS separators into one running stream,
and cut into fixed-length chunks; each chunk is a training example whose
labels are its input ids (the model shifts them).

- Fixed-length output: every chunk except an epoch's last is exactly
  max_length tokens, giving the same compute per step.
- No token is dropped: tokens past a chunk boundary carry over to the next
  chunk, so an epoch covers its unique-token budget exactly.
- Standard causal attention across the whole chunk (no block-diagonal masks).
"""

from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizer


class PackingIterableDataset(IterableDataset):
    """
    Packs a text dataset into fixed-length training chunks.

    One iteration is one epoch: a single pass over the dataset in a shuffled
    order. The trainer counts epochs by re-iterating (see trainer.begin_epoch).

    Args:
        dataset: HuggingFace dataset with a "text" column
        tokenizer: Tokenizer for encoding raw text
        max_length: Chunk length in tokens
        shuffle_seed: Base seed for the document shuffle. Epoch k shuffles with
            shuffle_seed + 1000 * k, so every epoch sees a different order.
    """

    def __init__(self, dataset, tokenizer: PreTrainedTokenizer, max_length: int = 2048,
                 shuffle_seed: int = 42):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._shuffle_seed = shuffle_seed
        self._epoch = 0

    def set_epoch(self, epoch: int):
        """Set the current epoch, so the next pass shuffles differently."""
        self._epoch = epoch

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Yield the epoch's fixed-length chunks, then the partial last chunk."""
        # keep_in_memory: the permutation depends only on the seed, and this
        # stops datasets writing an indices cache file (cache-*.arrow) into the
        # cached subset's directory for every new seed.
        source = self.dataset.shuffle(seed=self._shuffle_seed + self._epoch * 1000,
                                      keep_in_memory=True)
        buffer: List[int] = []
        for example in source:
            tokens = self.tokenizer.encode(example["text"], add_special_tokens=False)
            if not tokens:
                continue
            if buffer:
                buffer.append(self.tokenizer.eos_token_id)   # document separator
            buffer.extend(tokens)
            while len(buffer) >= self.max_length:
                chunk, buffer = buffer[:self.max_length], buffer[self.max_length:]
                yield {"input_ids": chunk, "labels": list(chunk)}
        if buffer:
            yield {"input_ids": buffer, "labels": list(buffer)}


def pad_batch(sequences: List[List[int]], pad_token_id: int,
              length: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """Right-pad token sequences to ``length`` (default: the longest), with
    labels -100 and attention 0 on the padding."""
    length = length if length is not None else max(len(s) for s in sequences)
    ids, labels, mask = [], [], []
    for s in sequences:
        s = s[:length]
        pad = length - len(s)
        ids.append(s + [pad_token_id] * pad)
        labels.append(s + [-100] * pad)
        mask.append([1] * len(s) + [0] * pad)
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long)}


class PackingPadCollator:
    """Batches packed chunks, padding the short last chunk of an epoch to
    ``pad_to_length`` (fixed shapes keep torch.compile from recompiling)."""

    def __init__(self, pad_token_id: int = 0, pad_to_length: Optional[int] = None):
        self.pad_token_id = pad_token_id
        self.pad_to_length = pad_to_length

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return pad_batch([ex["input_ids"] for ex in examples], self.pad_token_id,
                         self.pad_to_length)
