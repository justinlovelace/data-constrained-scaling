"""Corpora, tokenizer vocabulary, and the training and validation loaders.

Training packs documents into fixed-length chunks (see ``packing``);
validation evaluates each held-out document on its own, truncated to the
sequence length, in a fixed order.
"""

import json
import os

from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer

from dcscaling.train.collator import CausalLMCollator
from dcscaling.train.packing import PackingIterableDataset, PackingPadCollator

# Every run trains on the 10B-token sample of one of these corpora.
CORPORA = {
    "fineweb": "HuggingFaceFW/fineweb",
    "fineweb_edu": "HuggingFaceFW/fineweb-edu",
}
CORPUS_SUBSET = "sample-10BT"


def load_corpus(name: str) -> Dataset:
    """The full ``sample-10BT`` split of a corpus (non-streaming, tens of GB)."""
    if name not in CORPORA:
        raise ValueError(f"Unknown corpus {name!r}; expected one of {sorted(CORPORA)}")
    return load_dataset(CORPORA[name], CORPUS_SUBSET, split="train", streaming=False)


SUBSET_INFO = "subset.json"


def write_subset_info(path: str, budget_tokens: int, tokens: int, documents: int) -> None:
    """Record what a cached subset holds. Written last, so a subset without it
    is incomplete."""
    with open(os.path.join(path, SUBSET_INFO), "w") as f:
        json.dump({"budget_tokens": budget_tokens, "tokens": tokens, "documents": documents}, f,
                  indent=2)


def check_subset(path: str, unique_token_budget: int) -> dict:
    """Check that the subset at ``path`` was cached for ``unique_token_budget``."""
    info_path = os.path.join(path, SUBSET_INFO)
    if not os.path.isfile(info_path):
        raise ValueError(f"{path} has no {SUBSET_INFO}; cache the subset with "
                         f"python -m scripts.cache_subsets")
    with open(info_path) as f:
        info = json.load(f)
    if info["budget_tokens"] != unique_token_budget:
        raise ValueError(f"{path} was cached for a budget of {info['budget_tokens']:,} tokens, "
                         f"not --unique_token_budget {unique_token_budget:,}")
    return info


def reserve_extra_vocab(
    tokenizer: PreTrainedTokenizer,
    num_extra_tokens: int = 107,
) -> PreTrainedTokenizer:
    """Add unused, reserved vocabulary slots.

    Kept for compatibility: the paper's models were trained with these slots,
    so the default reproduces their vocabulary and parameter counts.
    """
    reserved = [f"<reserved_{i}>" for i in range(num_extra_tokens)]
    tokenizer.add_special_tokens({"additional_special_tokens": reserved})
    return tokenizer


def train_loader(dataset, tokenizer, batch_size: int, max_length: int, seed: int) -> DataLoader:
    """Packed training batches: documents joined with EOS, cut into max_length
    chunks, reshuffled every epoch with seed + 1000 * epoch."""
    packed = PackingIterableDataset(dataset, tokenizer, max_length=max_length, shuffle_seed=seed)
    return DataLoader(
        packed,
        batch_size=batch_size,
        collate_fn=PackingPadCollator(pad_token_id=tokenizer.pad_token_id or 0,
                                      pad_to_length=max_length),
        num_workers=0,  # IterableDataset with state, use main process
    )


def val_loader(dataset, tokenizer, batch_size: int, max_length: int,
               num_workers: int = 4) -> DataLoader:
    """Validation batches: one document per row, truncated to max_length,
    in the split's fixed order so the metric does not depend on RNG state."""
    collator = CausalLMCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator,
                      num_workers=num_workers, drop_last=False)
