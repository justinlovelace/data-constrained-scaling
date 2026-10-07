"""Train one run of the study: a model of a given size for a given number of
epochs over a cached, exact-size unique-token budget.

    python -m dcscaling.train.trainer --model_size 125m \\
        --cached_data_dir data/cached_subsets/fineweb/400M \\
        --unique_token_budget 400000000 --num_repeats 4 --output_dir checkpoints/125m_400M_4ep

Defaults are the paper's hyperparameters. scripts/scaling_study/run_single.sh
builds these commands for the study's grid.

One GPU per run: the study was run that way, and max_steps is computed from a
per-device batch, so multi-process training would need a different step count.
"""

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from typing import Optional

import torch
import wandb
from accelerate import Accelerator
from datasets import load_from_disk
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import AutoTokenizer

from dcscaling.train.data import check_subset, reserve_extra_vocab, train_loader, val_loader
from dcscaling.train.models import (
    ATTENTION, MODEL_CONFIGS, check_attention, create_model_from_scratch,
)


@dataclass
class TrainConfig:
    """One run. Defaults are the paper's."""
    unique_token_budget: int                 # unique tokens per epoch (U_D)
    cached_data_dir: str                     # exact-size subset from scripts/cache_subsets.py
    num_repeats: int = 1                     # epochs over the budget
    cached_val_dir: Optional[str] = None     # default: the val/ sibling of cached_data_dir

    model_size: str = "125m"
    model_name: str = "meta-llama/Llama-2-7b-hf"   # architecture template and tokenizer
    num_extra_vocab_tokens: int = 107        # reserved slots; kept for compatibility
    attention: str = "sdpa"                  # or "flash_attention_2"; see models.ATTENTION

    max_length: int = 512
    batch_size: int = 128
    gradient_accumulation_steps: int = 1     # effective batch = batch_size * this = 128
    learning_rate: float = 2e-4
    weight_decay: float = 0.1
    warmup_ratio: float = 0.01               # then cosine decay to 10% of peak
    mixed_precision: str = "bf16"
    compile: bool = True
    num_workers: int = 4                     # validation loader
    seed: int = 42                           # document order and weight init

    eval_interval: int = 500                 # optimizer steps between validation evals

    output_dir: str = "checkpoints"
    resume_from: Optional[str] = None        # an epoch_<k> checkpoint
    auto_resume: bool = False                # resume from the latest epoch_<k> in output_dir
    wandb_project: str = "data-constrained-scaling"   # "" disables W&B
    wandb_name: Optional[str] = None
    log_interval: int = 10


def build_parser() -> argparse.ArgumentParser:
    defaults = {f.name: f.default for f in dataclasses.fields(TrainConfig)}
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unique_token_budget", type=int, required=True)
    p.add_argument("--cached_data_dir", required=True)
    p.add_argument("--num_repeats", type=int, default=defaults["num_repeats"])
    p.add_argument("--cached_val_dir", default=None)
    p.add_argument("--model_size", default=defaults["model_size"], choices=sorted(MODEL_CONFIGS))
    p.add_argument("--model_name", default=defaults["model_name"])
    p.add_argument("--num_extra_vocab_tokens", type=int, default=defaults["num_extra_vocab_tokens"])
    p.add_argument("--attention", default=defaults["attention"], choices=ATTENTION)
    p.add_argument("--max_length", type=int, default=defaults["max_length"])
    p.add_argument("--batch_size", type=int, default=defaults["batch_size"])
    p.add_argument("--gradient_accumulation_steps", type=int,
                   default=defaults["gradient_accumulation_steps"])
    p.add_argument("--learning_rate", type=float, default=defaults["learning_rate"])
    p.add_argument("--weight_decay", type=float, default=defaults["weight_decay"])
    p.add_argument("--warmup_ratio", type=float, default=defaults["warmup_ratio"])
    p.add_argument("--mixed_precision", default=defaults["mixed_precision"],
                   choices=["no", "fp16", "bf16"])
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--num_workers", type=int, default=defaults["num_workers"])
    p.add_argument("--seed", type=int, default=defaults["seed"])
    p.add_argument("--eval_interval", type=int, default=defaults["eval_interval"])
    p.add_argument("--output_dir", default=defaults["output_dir"])
    p.add_argument("--resume_from", default=None)
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--wandb_project", default=defaults["wandb_project"])
    p.add_argument("--wandb_name", default=None)
    return p


def config_from_args(args) -> TrainConfig:
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    return TrainConfig(**{k: v for k, v in vars(args).items() if k in names})


# ============================================================
# Epochs, checkpoints, resuming
# ============================================================

def begin_epoch(loader, epoch: int):
    """Iterator over one epoch of the packed training loader, in ``epoch``'s
    document order (the packing dataset shuffles with seed + 1000 * epoch).

    The epoch is set on the accelerate-prepared loader, not the dataset: the
    prepared loader re-sets the dataset's epoch from its own counter on every
    iter(), and that counter restarts at 0 in a resumed process.
    """
    loader.set_epoch(epoch)
    return iter(loader)


RESUME_FILE = "resume.json"


def save_epoch(accelerator, output_dir: str, position: dict):
    """Save the checkpoint that ends epoch ``position["epoch"]``, with the run's
    position in it, and remove older epoch checkpoints (only the latest is
    needed to resume).

    ``position`` holds ``epoch``, ``optimizer_step`` and ``tokens_seen``.
    ``resume.json`` is written last, so a checkpoint without it is incomplete.
    """
    save_path = os.path.join(output_dir, f"epoch_{position['epoch']}")
    os.makedirs(save_path, exist_ok=True)
    accelerator.save_state(save_path)
    if accelerator.is_main_process:
        with open(os.path.join(save_path, RESUME_FILE), "w") as f:
            json.dump(position, f, indent=2)
        print(f"Saved epoch checkpoint to {save_path}")
        _remove_epoch_checkpoints(output_dir, keep=os.path.basename(save_path))


def _remove_epoch_checkpoints(output_dir: str, keep: Optional[str] = None):
    for entry in os.listdir(output_dir):
        if re.fullmatch(r"epoch_\d+", entry) and entry != keep:
            shutil.rmtree(os.path.join(output_dir, entry))


DONE_FILE = "DONE.json"


def finish_run(output_dir: str, summary: dict):
    """Mark the run complete and drop its epoch checkpoints.

    Called once hf_last is written: a finished run keeps the exported model and
    DONE.json (final losses and position), not the optimizer state, which it
    can never resume from.
    """
    with open(os.path.join(output_dir, DONE_FILE), "w") as f:
        json.dump(summary, f, indent=2)
    _remove_epoch_checkpoints(output_dir)


def completed_run(output_dir: str) -> Optional[dict]:
    """The DONE.json summary of a finished run in ``output_dir``, or None."""
    path = os.path.join(output_dir, DONE_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def resume_position(checkpoint_dir: str) -> dict:
    """The position recorded in an epoch checkpoint (see ``save_epoch``)."""
    path = os.path.join(checkpoint_dir, RESUME_FILE)
    if not os.path.isfile(path):
        raise ValueError(f"{checkpoint_dir} has no {RESUME_FILE}; cannot resume from a "
                         f"checkpoint this trainer did not write")
    with open(path) as f:
        position = json.load(f)
    if position["epoch"] != _checkpoint_epoch(checkpoint_dir):
        raise ValueError(f"{path} records epoch {position['epoch']}, but the checkpoint is "
                         f"{os.path.basename(os.path.normpath(checkpoint_dir))}")
    return position


# Options that do not change what is trained, so a resumed run may change them.
_BOOKKEEPING = {"resume_from", "auto_resume", "wandb_project", "wandb_name", "log_interval",
                "eval_interval", "num_workers", "compile", "attention"}
_BATCH_SPLIT = {"batch_size", "gradient_accumulation_steps"}   # only their product matters


def write_config(config: TrainConfig) -> None:
    os.makedirs(config.output_dir, exist_ok=True)
    with open(os.path.join(config.output_dir, "train_config.json"), "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)


def check_resume_config(config: TrainConfig) -> None:
    """Refuse to resume into an output directory trained with other settings."""
    path = os.path.join(config.output_dir, "train_config.json")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        saved = json.load(f)
    current = dataclasses.asdict(config)
    diff = [f"{k} {saved.get(k)!r} -> {current[k]!r}" for k in sorted(current)
            if k not in _BOOKKEEPING | _BATCH_SPLIT and saved.get(k) != current[k]]
    # The micro-batch split may change (e.g. on a smaller GPU); the batch may not.
    batch = [saved.get("batch_size", 0) * saved.get("gradient_accumulation_steps", 0),
             config.batch_size * config.gradient_accumulation_steps]
    if batch[0] != batch[1]:
        diff.append(f"effective batch {batch[0]} -> {batch[1]}")
    if diff:
        raise ValueError(f"{config.output_dir} was trained with different settings: "
                         + ", ".join(diff))


def find_latest_epoch_checkpoint(output_dir: str):
    """(path, epoch) of the highest complete epoch_<k> checkpoint, or (None, 0).

    A checkpoint without resume.json was interrupted while saving and is skipped.
    """
    if not os.path.isdir(output_dir):
        return None, 0
    epochs = [int(m.group(1)) for e in os.listdir(output_dir)
              if (m := re.fullmatch(r"epoch_(\d+)", e))
              and os.path.isfile(os.path.join(output_dir, e, RESUME_FILE))]
    if not epochs:
        return None, 0
    return os.path.join(output_dir, f"epoch_{max(epochs)}"), max(epochs)


def _checkpoint_epoch(path: str) -> int:
    m = re.fullmatch(r"epoch_(\d+)", os.path.basename(os.path.normpath(path)))
    if m is None:
        raise ValueError(f"{path} is not an epoch_<k> checkpoint written by this trainer")
    return int(m.group(1))


def unwrap_for_export(model):
    """Unwrap DDP and torch.compile down to the bare model for HF export.

    Deliberately does not use accelerate.unwrap_model: accelerate 1.12 reads
    ``_orig_mod`` from ``model.__dict__``, but for an ``OptimizedModule`` it
    lives in ``_modules``, so a compiled model raises KeyError at export.
    """
    parallel_types = (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)
    unwrapped = model
    for _ in range(8):  # wrappers nest at most a couple deep
        if isinstance(unwrapped, parallel_types):
            unwrapped = unwrapped.module
        elif hasattr(unwrapped, "_orig_mod"):
            unwrapped = unwrapped._orig_mod
        else:
            return unwrapped
    raise RuntimeError(f"Could not unwrap model for export; still {type(unwrapped).__name__}")


# ============================================================
# Evaluation and schedule
# ============================================================

@torch.no_grad()
def evaluate(model, eval_loader):
    """Mean next-token loss over the whole validation split, weighted by each
    batch's label count."""
    # No model.eval()/train() toggling: Llama has no dropout or batch norm, and
    # toggling under torch.compile recompiles the backward graph, which can OOM
    # on large models (750m+).
    torch.cuda.empty_cache()
    total_loss, total_tokens = 0.0, 0
    for batch in eval_loader:
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
        num_tokens = (batch["labels"] != -100).sum().item()
        total_loss += outputs.loss.item() * num_tokens
        total_tokens += num_tokens
        del outputs
    torch.cuda.empty_cache()
    return total_loss / total_tokens if total_tokens else float("inf")


def cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int,
                                min_lr_ratio: float = 0.1):
    """Linear warmup, then cosine decay from the peak to min_lr_ratio * peak."""
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio,
                   min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ============================================================
# Training
# ============================================================

def train(config: TrainConfig):
    torch.set_float32_matmul_precision("high")  # TF32 matmuls on Ampere+
    done = completed_run(config.output_dir)
    if done is not None:
        print(f"{config.output_dir} is a finished run (final val loss {done['val_loss']:.4f}); "
              f"nothing to do.")
        return
    # Resume from an epoch checkpoint, if any: its settings must match this run's.
    resume_path = config.resume_from
    if resume_path is None and config.auto_resume:
        resume_path, _ = find_latest_epoch_checkpoint(config.output_dir)
    if resume_path:
        check_resume_config(config)
    check_subset(config.cached_data_dir, config.unique_token_budget)
    check_attention(config.attention)          # before any loading, so a bad setup fails fast

    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = reserve_extra_vocab(tokenizer, num_extra_tokens=config.num_extra_vocab_tokens)

    model = create_model_from_scratch(tokenizer, model_size=config.model_size,
                                      base_model=config.model_name,
                                      attention=config.attention)
    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model has {n_params:,} parameters ({n_params / 1e6:.1f}M)")
        write_config(config)
        model.config.save_pretrained(config.output_dir)

    # Training data: an exact-size cached subset, packed and reshuffled each epoch.
    train_dataset = load_from_disk(config.cached_data_dir)
    loader = train_loader(train_dataset, tokenizer, config.batch_size, config.max_length, config.seed)
    samples_per_epoch = config.unique_token_budget // config.max_length  # for the epoch counter

    # Validation: the 1,000 held-out documents, disjoint from every subset.
    val_dir = config.cached_val_dir or os.path.join(
        os.path.dirname(os.path.normpath(config.cached_data_dir)), "val")
    if not os.path.isdir(val_dir):
        raise ValueError(f"Validation split not found at {val_dir}. scripts/cache_subsets.py "
                         f"writes it beside the training subsets; or pass --cached_val_dir.")
    vloader = val_loader(load_from_disk(val_dir), tokenizer, config.batch_size, config.max_length,
                         config.num_workers)
    if accelerator.is_main_process:
        print(f"Train: {config.cached_data_dir} ({len(train_dataset):,} docs)  "
              f"Val: {val_dir}")

    tokens_per_step = config.batch_size * config.gradient_accumulation_steps * config.max_length
    max_steps = (config.unique_token_budget * config.num_repeats) // tokens_per_step
    num_warmup_steps = int(config.warmup_ratio * max_steps)
    if accelerator.is_main_process:
        print(f"Training steps: {max_steps} | Warmup: {num_warmup_steps}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay, betas=(0.9, 0.95))
    scheduler = cosine_schedule_with_warmup(optimizer, num_warmup_steps, max_steps)
    model, optimizer, loader, vloader, scheduler = accelerator.prepare(
        model, optimizer, loader, vloader, scheduler)

    # The data restarts at the start of the resumed epoch, in that epoch's order.
    start_epoch, optimizer_step, tokens_seen = 0, 0, 0
    if resume_path:
        position = resume_position(resume_path)
        accelerator.load_state(resume_path)
        start_epoch = position["epoch"]
        optimizer_step, tokens_seen = position["optimizer_step"], position["tokens_seen"]
        if accelerator.is_main_process:
            print(f"Resumed from {resume_path}: epoch {start_epoch}, step {optimizer_step}")

    # Compile last: accelerate then tracks and checkpoints the plain module, so a
    # checkpoint resumes the same with or without --no_compile.
    if config.compile:
        model = torch.compile(model)

    wandb_id_path = os.path.join(config.output_dir, "wandb_run_id.txt")
    if accelerator.is_main_process and config.wandb_project:
        run_id = None
        if resume_path and os.path.exists(wandb_id_path):
            with open(wandb_id_path) as f:
                run_id = f.read().strip()
        wandb.init(project=config.wandb_project, config=dataclasses.asdict(config),
                   name=config.wandb_name or f"{config.model_size}_{config.num_repeats}ep",
                   id=run_id, resume="allow" if run_id else None)
        with open(wandb_id_path, "w") as f:
            f.write(wandb.run.id)

    def log(metrics):
        if accelerator.is_main_process and config.wandb_project:
            wandb.log(metrics)

    model.train()
    train_iter = begin_epoch(loader, start_epoch)
    # Training ends at max_steps optimizer steps, whatever the micro-batch
    # split, so a run may resume with a different --gradient_accumulation_steps.
    progress_bar = tqdm(total=max_steps, initial=optimizer_step,
                        disable=not accelerator.is_main_process)
    running_loss, tokens_since_last_log, train_loss = 0.0, 0, None
    current_epoch, samples_in_epoch = start_epoch, 0

    while optimizer_step < max_steps:
        try:
            batch = next(train_iter)
            samples_in_epoch += config.batch_size
        except StopIteration:
            current_epoch += 1
            epoch_val_loss = evaluate(model, vloader)
            if accelerator.is_main_process:
                print(f"\nEpoch {current_epoch} | Val Loss: {epoch_val_loss:.4f}")
            log({"val/causal_lm_loss": epoch_val_loss, "train/step": optimizer_step,
                 "train/epoch": float(current_epoch)})
            save_epoch(accelerator, config.output_dir,
                       {"epoch": current_epoch, "optimizer_step": optimizer_step,
                        "tokens_seen": tokens_seen})
            train_iter = begin_epoch(loader, current_epoch)
            batch = next(train_iter)
            samples_in_epoch = config.batch_size

        with accelerator.accumulate(model):
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            labels=batch["labels"])
            loss = outputs.loss
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            optimizer_step += 1
            progress_bar.update(1)
        running_loss += loss.item()
        batch_tokens = batch["attention_mask"].sum().item()
        tokens_seen += batch_tokens
        tokens_since_last_log += batch_tokens

        if not (accelerator.sync_gradients and optimizer_step > 0):
            continue
        continuous_epoch = current_epoch + samples_in_epoch / samples_per_epoch
        if optimizer_step % config.log_interval == 0:
            n = config.log_interval * config.gradient_accumulation_steps
            lr, train_loss = scheduler.get_last_lr()[0], running_loss / n
            progress_bar.set_postfix({"loss": f"{train_loss:.4f}",
                                      "epoch": f"{continuous_epoch:.2f}", "lr": f"{lr:.2e}",
                                      "tok": f"{tokens_seen / 1e6:.1f}M"})
            log({"train/loss": train_loss, "train/learning_rate": lr,
                 "train/tokens_seen": tokens_seen, "train/tokens_per_batch": tokens_since_last_log / n,
                 "train/epoch": continuous_epoch, "train/step": optimizer_step})
            running_loss, tokens_since_last_log = 0.0, 0
        if optimizer_step % config.eval_interval == 0:
            val_loss = evaluate(model, vloader)
            if accelerator.is_main_process:
                print(f"\nStep {optimizer_step} (epoch {continuous_epoch:.2f}) | Val Loss: {val_loss:.4f}")
            log({"val/causal_lm_loss": val_loss, "train/step": optimizer_step,
                 "train/epoch": continuous_epoch})

    del train_iter  # release dataloader workers

    final_val_loss = evaluate(model, vloader)
    if accelerator.is_main_process:
        print(f"\nFinal Val Loss: {final_val_loss:.4f}")
    log({"val/causal_lm_loss": final_val_loss, "train/step": optimizer_step,
         "train/epoch": current_epoch + samples_in_epoch / samples_per_epoch})

    if accelerator.is_main_process:
        hf_last_path = os.path.join(config.output_dir, "hf_last")
        os.makedirs(hf_last_path, exist_ok=True)
        unwrap_for_export(model).save_pretrained(hf_last_path)
        tokenizer.save_pretrained(hf_last_path)
        print(f"Saved HF checkpoint to {hf_last_path}")
        # Only once the model is exported: a rerun of a run that stopped before
        # this point resumes from its last epoch checkpoint instead.
        finish_run(config.output_dir, {
            "val_loss": final_val_loss, "train_loss": train_loss, "epochs": config.num_repeats,
            "optimizer_step": optimizer_step, "tokens_seen": tokens_seen})
        if config.wandb_project:
            wandb.finish()
    accelerator.free_memory()


def main(argv=None):
    config = config_from_args(build_parser().parse_args(argv))
    import random

    import numpy as np
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    train(config)


if __name__ == "__main__":
    main()
