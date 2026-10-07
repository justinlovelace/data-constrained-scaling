"""
Cache exact token-budget subsets of a dataset for reproducible multi-epoch training.

Loads the full dataset (non-streaming), shuffles it with a fixed seed (unless
--no_shuffle), reserves the last VAL_HOLDOUT documents as the held-out
validation split (which the trainer evaluates on), then iterates from the front
and saves exactly enough documents to meet each target token budget. This
guarantees:
  1. Training and validation sets are disjoint
  2. Smaller budgets are strict subsets of larger budgets
  3. Token counts are exact (real tokenizer, not heuristics)

Usage:
    # Cache two budgets for fineweb
    python -m scripts.cache_subsets --dataset fineweb --budgets 3B 6B

    # Cache several budgets at once; smaller ones are prefixes of larger ones
    python -m scripts.cache_subsets --dataset fineweb_edu --budgets 50M 100M 200M

    # Custom output directory
    python -m scripts.cache_subsets --dataset fineweb --budgets 100M --output_dir data/my_cache
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

from dcscaling.train.data import SUBSET_INFO, load_corpus, write_subset_info

# Number of documents reserved at the end of each dataset for validation. The
# trainer reads them from <output_dir>/<dataset>/val, written below.
VAL_HOLDOUT = 1000

# Records how the corpus was split; written once the validation split is saved.
SPLIT_INFO = "split.json"
BUDGET_SHORTHANDS = {
    "5M": 5_000_000,
    "10M": 10_000_000,
    "25M": 25_000_000,
    "50M": 50_000_000,
    "100M": 100_000_000,
    "200M": 200_000_000,
    "250M": 250_000_000,
    "400M": 400_000_000,
    "500M": 500_000_000,
    "800M": 800_000_000,
    "1B": 1_000_000_000,
    "1500M": 1_500_000_000,
    "3B": 3_000_000_000,
    "6B": 6_000_000_000,
}


def _check_split(root: Path, split: dict) -> bool:
    """Whether the validation split is already cached with these settings.

    Raises if it was cached with different settings (a different shuffle would
    let training subsets overlap the cached validation split) or incompletely.
    """
    info_path, val_path = root / SPLIT_INFO, root / "val"
    if not info_path.exists():
        if val_path.exists():
            raise ValueError(f"{val_path} exists without {info_path}: an incomplete cache. "
                             f"Remove it and re-run.")
        return False
    with open(info_path) as f:
        cached = json.load(f)
    diff = sorted(k for k in split if cached.get(k) != split[k])
    if diff:
        raise ValueError(f"{root} was split with {cached}; this run asks for {split} "
                         f"(differs in {diff}). Use a different --output_dir.")
    return True


def cache_subsets(
    dataset_name: str,
    budgets: list[tuple[str, int]],
    tokenizer,
    output_dir: Path,
    shuffle: bool = True,
    seed: int = 42,
    load=load_corpus,
    val_holdout: int = VAL_HOLDOUT,
):
    """Cache the validation split and one training subset per (label, budget).

    The corpus is shuffled with ``seed`` (unless ``shuffle`` is off), and its
    last ``val_holdout`` documents become the validation split; training subsets
    are prefixes of the documents before them, each ending at the first document
    that brings it to its token budget. A single pass serves every budget,
    smallest first. Each subset records its budget and token count in
    subset.json, which the trainer checks. ``load`` returns the full corpus for
    ``dataset_name``.
    """
    root = output_dir / dataset_name
    split = {"shuffle": shuffle, "seed": seed if shuffle else None, "val_documents": val_holdout}
    val_done = _check_split(root, split)

    todo = []
    for label, budget in sorted(budgets, key=lambda x: x[1]):
        path = root / label
        if not path.exists():
            todo.append((label, budget))
        elif not (path / SUBSET_INFO).exists():
            raise ValueError(f"{path} is an incomplete subset (no {SUBSET_INFO}). "
                             f"Remove it and re-run.")
        else:
            print(f"  Already cached: {path}")
    if val_done and not todo:
        return

    print(f"  Loading {dataset_name} (non-streaming)...")
    corpus = load(dataset_name)
    if shuffle:
        print(f"  Shuffling with seed={seed}...")
        corpus = corpus.shuffle(seed=seed)
    total_docs = len(corpus)
    train_docs = total_docs - val_holdout
    if train_docs <= 0:
        raise ValueError(f"{dataset_name} has {total_docs} documents, too few to hold out "
                         f"{val_holdout} for validation")

    if not val_done:
        root.mkdir(parents=True, exist_ok=True)
        corpus.select(range(train_docs, total_docs)).save_to_disk(str(root / "val"))
        with open(root / SPLIT_INFO, "w") as f:
            json.dump(split, f, indent=2)
        print(f"  Saved val: last {val_holdout} of {total_docs:,} documents -> {root / 'val'}")
    if not todo:
        return

    # Only document indices are accumulated; each subset is materialized from
    # the memory-mapped corpus, so memory stays flat for multi-billion-token
    # budgets.
    kept, tokens = [], 0
    pbar = tqdm(total=todo[-1][1], unit="tok", unit_scale=True, desc="Tokenizing")
    for i in range(train_docs):
        if not todo:
            break
        n = len(tokenizer.encode(corpus[i]["text"], add_special_tokens=False))
        if n == 0:
            continue
        kept.append(i)
        tokens += n
        pbar.update(n)
        while todo and tokens >= todo[0][1]:
            label, budget = todo.pop(0)
            path = root / label
            corpus.select(kept).save_to_disk(str(path))
            write_subset_info(str(path), budget_tokens=budget, tokens=tokens, documents=len(kept))
            print(f"  Saved {label}: {len(kept):,} documents ({tokens:,} tokens) -> {path}")
    pbar.close()

    if todo:
        raise ValueError(f"The {train_docs:,} training documents of {dataset_name} hold only "
                         f"{tokens:,} tokens; cannot cache {[label for label, _ in todo]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cache exact token-budget dataset subsets")
    parser.add_argument("--dataset", type=str, required=True, choices=["fineweb", "fineweb_edu"])
    parser.add_argument("--budgets", type=str, nargs="+", required=True,
                        help="Token budgets (e.g. 50M 100M 1500M 3B)")
    parser.add_argument("--output_dir", type=str, default="data/cached_subsets")
    parser.add_argument("--tokenizer", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--no_shuffle", dest="shuffle", action="store_false",
                        help="Split the corpus in its stored order instead of shuffling "
                             "it with --seed first")
    parser.add_argument("--seed", type=int, default=42,
                        help="Shuffle seed (default: 42)")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    print(f"Dataset: {args.dataset}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Output: {output_dir}")
    print()

    budgets = []
    for budget_str in args.budgets:
        budget_str = budget_str.upper()
        if budget_str in BUDGET_SHORTHANDS:
            budgets.append((budget_str, BUDGET_SHORTHANDS[budget_str]))
            continue
        scale = {"M": 1e6, "B": 1e9}.get(budget_str[-1:], 1.0)
        try:
            tokens = float(budget_str[:-1] if scale != 1.0 else budget_str) * scale
        except ValueError:
            parser.error(f"cannot parse budget {budget_str!r}; use e.g. 400M, 1.5B or 4e8")
        budgets.append((budget_str, int(tokens)))

    cache_subsets(
        dataset_name=args.dataset,
        budgets=budgets,
        tokenizer=tokenizer,
        output_dir=output_dir,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()