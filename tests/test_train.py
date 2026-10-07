"""Training: data caching and packing, resuming, model configs, and the launch
scripts. None of these need a GPU, the network, or the gated Llama-2 repository."""

import dataclasses
import os
import shlex
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset, load_from_disk
from torch.utils.data import DataLoader

from dcscaling.constants import MODEL_PARAMS
from dcscaling.runs import ARMS, load_arm
from dcscaling.train import data, trainer
from dcscaling.train.collator import CausalLMCollator
from dcscaling.train.models import MODEL_CONFIGS, check_attention
from dcscaling.train.packing import PackingIterableDataset, PackingPadCollator
from scripts import cache_subsets
from tests.conftest import REPO_ROOT

EOS = 2


def _tokenizer():
    """One token per whitespace-separated word, numbered from 10."""
    def encode(text, add_special_tokens=False, max_length=None, truncation=False):
        ids = list(range(10, 10 + len(text.split())))
        return ids[:max_length] if truncation else ids

    tok = MagicMock()
    tok.eos_token_id, tok.pad_token_id, tok.encode = EOS, 0, encode
    return tok


class _Docs:
    """A text dataset that records the seed of every shuffle."""

    def __init__(self, lengths, seeds=None):
        self.docs = [{"text": " ".join(["w"] * n)} for n in lengths]
        self.seeds = seeds if seeds is not None else []

    def shuffle(self, seed=None, keep_in_memory=False):
        self.seeds.append(seed)
        return self.docs


# ------------------------------------------------------------------ data

def test_cached_subsets_meet_their_budget_and_are_disjoint_from_val(tmp_path):
    corpus = Dataset.from_dict({"text": [" ".join([f"d{i}"] * 10) for i in range(40)]})
    cache_subsets.cache_subsets("fineweb", [("50", 50), ("100", 100)], _tokenizer(), Path(tmp_path),
                                load=lambda name: corpus, val_holdout=5)
    root = tmp_path / "fineweb"
    for label, budget in (("50", 50), ("100", 100)):
        data.check_subset(str(root / label), budget)
    with pytest.raises(ValueError, match="budget"):
        data.check_subset(str(root / "50"), 100)
    val = set(load_from_disk(str(root / "val"))["text"])
    small, large = (load_from_disk(str(root / k))["text"] for k in ("50", "100"))
    assert len(val) == 5 and not val & set(large)
    assert small == large[:len(small)]                     # smaller budgets are prefixes


def test_packing_joins_documents_with_eos_into_fixed_chunks():
    packed = list(PackingIterableDataset(_Docs([7, 7, 3]), _tokenizer(), max_length=10))
    stream = [t for chunk in packed for t in chunk["input_ids"]]
    assert [len(c["input_ids"]) for c in packed] == [10, 9]       # 7 + 1 + 7 + 1 + 3 tokens
    assert stream.count(EOS) == 2 and all(c["labels"] == c["input_ids"] for c in packed)

    batch = PackingPadCollator(pad_token_id=0, pad_to_length=10)(packed)
    assert batch["input_ids"][1].tolist()[-1] == 0
    assert batch["labels"][1].tolist()[-1] == -100 and batch["attention_mask"][1].sum() == 9


def test_validation_batches_truncate_and_mask_padding():
    batch = CausalLMCollator(_tokenizer(), max_length=4)([{"text": "a b"}, {"text": "a b c d e"}])
    assert batch["input_ids"].shape == (2, 4)
    assert batch["attention_mask"][0].tolist() == [1, 1, 0, 0]
    assert batch["labels"][0].tolist() == [10, 11, -100, -100]


def test_each_epoch_has_its_own_document_order():
    """A run resumed at epoch 3 must shuffle with epoch 3's seed. Setting the epoch
    on the dataset alone is not enough: accelerate's prepared loader re-sets it
    from its own counter, which restarts at 0 in a new process."""
    seeds = []
    ds = PackingIterableDataset(_Docs([30] * 40, seeds), _tokenizer(), max_length=16,
                                shuffle_seed=42)
    loader = Accelerator(cpu=True).prepare(
        DataLoader(ds, batch_size=4, collate_fn=PackingPadCollator(0, 16)))
    for epoch in range(2):
        for _ in trainer.begin_epoch(loader, epoch):
            pass
    next(trainer.begin_epoch(loader, 3))
    assert seeds == [42, 1042, 3042]


# ------------------------------------------------------------------ resuming

def test_resume_restores_the_recorded_position(tmp_path):
    acc = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    acc.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
    position = {"epoch": 1, "optimizer_step": 2, "tokens_seen": 320}
    trainer.save_epoch(acc, str(tmp_path), position)
    (tmp_path / "epoch_2").mkdir()          # a save interrupted before resume.json
    assert trainer.find_latest_epoch_checkpoint(str(tmp_path)) == (str(tmp_path / "epoch_1"), 1)
    assert trainer.resume_position(str(tmp_path / "epoch_1")) == position

    # finishing drops the epoch checkpoints; DONE.json marks the run complete
    assert trainer.completed_run(str(tmp_path)) is None
    trainer.finish_run(str(tmp_path), {"val_loss": 3.2})
    assert trainer.completed_run(str(tmp_path)) == {"val_loss": 3.2}
    assert trainer.find_latest_epoch_checkpoint(str(tmp_path)) == (None, 0)


def test_defaults_are_the_papers_and_a_resume_must_keep_them(tmp_path):
    config = trainer.config_from_args(trainer.build_parser().parse_args(
        ["--unique_token_budget", "100", "--cached_data_dir", "x", "--output_dir", str(tmp_path)]))
    assert (config.learning_rate, config.weight_decay, config.warmup_ratio, config.max_length,
            config.batch_size * config.gradient_accumulation_steps,
            config.mixed_precision) == (2e-4, 0.1, 0.01, 512, 128, "bf16")
    trainer.write_config(config)
    trainer.check_resume_config(dataclasses.replace(config, wandb_name="other", compile=False,
                                                    batch_size=32, gradient_accumulation_steps=4))
    with pytest.raises(ValueError, match="learning_rate"):
        trainer.check_resume_config(dataclasses.replace(config, learning_rate=1e-3))
    with pytest.raises(ValueError, match="effective batch"):
        trainer.check_resume_config(dataclasses.replace(config, batch_size=64))


# ------------------------------------------------------------------ models

# The paper's model tables: name -> (d_model, layers, heads, d_ff)
PAPER_MODELS = {
    "15m": (192, 6, 3, 768), "25m": (256, 8, 4, 1024), "35m": (320, 9, 5, 1280),
    "50m": (384, 10, 6, 1536), "125m": (768, 12, 12, 2048), "250m": (1024, 14, 16, 2816),
    "500m": (1280, 20, 10, 3584), "750m": (1536, 24, 12, 4096), "1b": (1792, 26, 14, 4864),
    "280m": (1024, 17, 16, 2816), "350m": (1024, 24, 8, 2816), "390m": (1152, 20, 9, 3072),
    "550m": (1280, 23, 10, 3584), "700m": (1408, 24, 11, 4096), "830m": (1536, 26, 12, 4096),
    "950m": (1536, 30, 12, 4096), "2.2b": (2304, 32, 18, 6144), "2.5b": (2560, 30, 20, 6912),
    "3b": (2688, 32, 21, 6912), "5b": (3328, 36, 26, 8960),
}


def test_model_configs_and_parameter_counts_are_the_papers():
    """MODEL_PARAMS follows from each config at vocab 32,100: untied embeddings
    and lm_head, MHA, SwiGLU, RMSNorm."""
    assert set(MODEL_CONFIGS) == set(PAPER_MODELS) == set(MODEL_PARAMS)
    for name, (d, layers, heads, d_ff) in PAPER_MODELS.items():
        c = MODEL_CONFIGS[name]
        assert (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                c["intermediate_size"]) == (d, layers, heads, d_ff), name
        total = 2 * 32100 * d + layers * (4 * d * d + 3 * d * d_ff + 2 * d) + d
        assert total == pytest.approx(MODEL_PARAMS[name], abs=0.006e6), name


def test_flash_attention_fails_loudly_rather_than_falling_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="flash-attn"):
        check_attention("flash_attention_2")
    assert check_attention("sdpa") == "sdpa"


# ------------------------------------------------------------------ launch scripts

def _sweep(*args):
    out = subprocess.run([os.path.join(REPO_ROOT, "scripts", "scaling_study", "run_sweep.sh"),
                          *args, "--dry-run"], capture_output=True, text=True, check=True)
    return [shlex.split(line) for line in out.stdout.strip().splitlines()]


def test_sweep_commands_are_the_papers_runs():
    """Every command runs from any directory with the paper's hyperparameters,
    and every arm's sweep runs are cells of the one grid."""
    parser, grid = trainer.build_parser(), set()
    for phase, n in (("1", 58), ("2", 85)):
        cmds = _sweep("--phase", phase)
        assert len(cmds) == n
        for argv in cmds:
            assert argv[:6] == ["cd", REPO_ROOT, "&&", "python", "-m", "dcscaling.train.trainer"]
            a = parser.parse_args(argv[6:])
            assert (a.max_length, a.learning_rate, a.batch_size * a.gradient_accumulation_steps,
                    a.weight_decay) == (512, 2e-4, 128, 0.1)
            grid.add((int(phase), a.model_size, os.path.basename(a.cached_data_dir), a.num_repeats))
    for arm in ARMS:
        df = load_arm(arm)
        df = df[(df["sweep_phase"] == 1) | (df["epochs"] > 1)]   # the sweep's own runs
        assert set(zip(df["sweep_phase"], df["model"], df["budget"], df["epochs"])) <= grid, arm


def test_sweep_weight_decay_spellings():
    """1 and 1.0, with either flag spelling, name the same arm."""
    for flag, wd in (("--weight-decay", "1.0"), ("--weight_decay", "1")):
        argv = _sweep("--phase", "1", flag, wd)[0]
        assert argv[argv.index("--output_dir") + 1].endswith("_wd100")
        assert float(argv[argv.index("--weight_decay") + 1]) == 1.0
