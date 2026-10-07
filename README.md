# Prescriptive Scaling Laws for Data-Constrained Training

Code and data for the COLM 2026 paper on scaling laws under data repetition.

The Chinchilla law assumes every training token is unique, which makes it a poor
guide once you start repeating a fixed corpus. We model the excess loss under
repetition with an **additive overfitting penalty**:

```
L(N, U_D, R_D) = E + A/N^alpha + B/(U_D * (1 + R_D))^beta + penalty(R_D, N, U_D)
```

where `U_D` is the unique token budget and `R_D = epochs - 1`. Repeated tokens
still reduce the data-sufficiency term, but repetition incurs a separate,
superlinear overfitting cost. Even the one-parameter form

```
penalty = P * R_D * N / U_D
```

outperforms prior effective-data formulations, and because it isolates
overfitting in a single coefficient `P`, it lets you compare training
configurations directly. As a case study we sweep weight decay and find `P`
falls monotonically with `lambda`.

All experiments are causal LM on FineWeb and FineWeb-Edu, spanning 15M-1B
parameters, 50M-6B unique tokens, and up to 16 epochs.

## Install

```bash
pip install -e .                       # the scaling-law library (numpy, pandas, scipy, torch)
pip install -e ".[train,figures,test]" # + training, the paper figures, and the tests
pip install -r requirements.txt        # or: the exact environment we tested (Python 3.10)
```

The command-line tools under `scripts/` run from the repository root as
`python -m scripts.<name>`. The library alone, with the run table and the
fitted laws, also installs without a clone:

```bash
pip install git+https://github.com/justinlovelace/data-constrained-scaling
```

Training and dataset caching use the `meta-llama/Llama-2-7b-hf` config and
tokenizer, a **gated** repository: accept its licence on the Hub and
`huggingface-cli login` first. Nothing else needs it.

## Quick start

```python
from dcscaling import allocate
from dcscaling.runs import load_law

law = load_law("standard", "additive_4p")        # the paper's four-parameter law
law.predict(N=7e8, U_D=2.5e8, epochs=5)          # predicted validation loss
allocate.optimal_epochs(law, C=5e18, U_D=2.5e8)  # -> (loss, N, epochs) = (3.13, 6.7e8, 5)
```

Or from the command line — what should I train with 250M unique tokens and
5e18 FLOPs?

```bash
python -m scripts.prescribe --arm standard --unique-tokens 250M --compute 5e18
```

To fit the laws to your own runs, pass a DataFrame with columns `N`, `U_D`,
`epochs`, `val_loss`:

```python
from dcscaling import fit
base = fit.fit_chinchilla(single_epoch_runs).base      # Phase 1
result = fit.fit_repetition("additive_4p", runs, base)  # Phase 2
result.law.params, result.r_squared_multi
```

## Layout

```
dcscaling/
  laws.py        the Chinchilla base law and the repetition forms
  fit.py         two-phase fitting (multi-start L-BFGS on a log-space Huber loss), bootstrap
  allocate.py    compute-optimal model size and epochs under a unique-data limit
  runs.py        loaders for the run table and the committed fits
  constants.py   parameter counts, data budgets
  data/runs.csv  every run behind the paper
  data/fits/     every fitted law we report for our runs
  train/         model configs, packed data, the trainer
scripts/
  fit.py         refit the committed laws
  prescribe.py   compute-optimal configs per law
  cache_subsets.py
  scaling_study/ launch the paper's grid (run_single.sh, run_sweep.sh)
  figures/       the paper figures
examples/        a single-file version of the fitter
```

The forms are named as in the paper: `muennighoff_d` (effective data
D-hat) and `muennighoff_dn` (D-hat plus N-hat) are the Muennighoff et al. (2023)
baselines; `additive_1p`, `additive_2p` and `additive_4p` are the paper's
equations 6-8, with overfitting coefficient `P`. `chinchilla` counts every
repeated token as fresh.

## Data

`dcscaling/data/runs.csv` holds every run behind the paper, one row per training run:

| study | dataset | lambda | n | n_multi |
|---|---|---|---|---|
| `standard` | FineWeb | 0.1 | 153 | 81 |
| `wd_sweep` | FineWeb | 0.5 / 1.0 / 3.0 | 138 each | 85 each |
| `fineweb_edu` | FineWeb-Edu | 0.1 | 135 | 82 |

| column | meaning |
|---|---|
| `study`, `dataset` | which sweep the run belongs to, and its pretraining corpus |
| `sweep_phase` | 1 = single-epoch sweep, 2 = multi-epoch sweep |
| `model` | model-size label (`15m` … `1b`); architectures in `dcscaling/train/models.py` |
| `params_total`, `params_nonembed` | parameter count with and without embeddings; the fits use `params_total` |
| `unique_tokens` | unique-token budget `U_D` |
| `epochs` | passes over the budget; `R_D = epochs - 1` |
| `weight_decay` | AdamW weight decay `lambda` |
| `val_loss`, `train_loss` | end-of-run losses (nats); no early stopping |

`dcscaling.runs.load_arm(arm)` returns the rows of one arm — `standard`,
`fineweb_edu`, or `wd0.1` … `wd3.0` — with `N`, `U_D`, `R_D` and `val_loss` named
as in the paper. Hyperparameters not in the table are constant across the
study (see [Training](#training)).

The Phase 1 (Chinchilla) fit uses the runs of the single-epoch sweep,
`dcscaling.runs.phase1_rows(df)`. The Phase 2 fit uses every run of an arm.

## Fits

Every fitted law we report for our runs is in `dcscaling/data/fits/`:

```
dcscaling/data/fits/standard/         # the main study (lambda = 0.1, FineWeb)
dcscaling/data/fits/fineweb_edu/      # the FineWeb-Edu replication
dcscaling/data/fits/wd_sweep/wd<λ>/   # the weight-decay sweep, lambda in {0.1, 0.5, 1.0, 3.0}
```

`wd_sweep/wd0.1` refits the standard study's runs for the weight-decay
appendix; the rest of the paper reports `standard`. Each directory holds
`chinchilla_params.json` (Phase 1), `repetition_results.json` (Phase 2: every
form's parameters, Huber loss, `R^2`, and `R^2` on the multi-epoch runs) and
`repetition_bootstrap.json` (the uncertainty of every Phase 2 parameter). To
refit from the run table:

```bash
python -m scripts.fit --arm standard                 # Phase 1, then every Phase 2 form
python -m scripts.fit --arm all                      # all six arms
python -m scripts.fit --arm wd1.0 --phase2-only      # keep the committed Phase 1
python -m scripts.fit --arm all --bootstrap --fits-root dcscaling/data/fits  # overwrite the committed fits
```

Refits go to `refits/` unless `--fits-root` says otherwise. The fits are
multi-start L-BFGS on a non-convex objective in float32, so a refit can differ
from the committed values slightly across machines: by up to 0.001 in `E` and
the exponents, about one percent in `A`, `B` and the Phase 2 parameters, and
the fourth decimal of `R^2`. The D-hat/N-hat baseline and the `lambda = 3.0`
two-parameter fit are not determined by the data (see below), so their
parameters can land far from the committed ones at the same Huber loss.

**Uncertainty.** The paper's ± values come from a bootstrap, off by default
because it refits every form 250 times (~20 min per arm on 12 cores):

```bash
python -m scripts.fit --arm standard --bootstrap
```

Runs are resampled with replacement within each model size, with Phase 1 held
fixed, and each resample is refit from the full multi-start grid. The output
records each parameter's `mad` (1.4826 × the median absolute deviation, the
paper's ±) and the parameters of every resample (`draws`). `--n-bootstrap`,
`--bootstrap-seed` and `--workers` control it; the committed files use 250
resamples, seed 42.

Two parameters are worth reading with care. `R*_N`, in the Muennighoff
`D-hat, N-hat` baseline, is not determined by the data: its correction vanishes
as `R*_N` grows, so large values fit equally well. And at `lambda = 3.0` the
overfitting penalty is negligible, so the fit does not determine it well.

## Prescriptions

The paper's prescriptive validation trains the configuration each law
recommends at a given unique-data and compute budget. `scripts/prescribe.py`
computes these, choosing whole epochs with `N = C / (6 U_D epochs)`; a `*` marks
a model or epoch count beyond what the arm's runs trained.

```bash
python -m scripts.prescribe --arm standard --unique-tokens 250M 500M --compute 5e18 1e19 2e19
python -m scripts.prescribe --arm wd1.0 --laws additive_4p --unique-tokens 250M 500M --compute 3e18 5e18 1e19 3e19
./scripts/scaling_study/run_single.sh --model 700m --data 250M --epochs 5
```

At `U_D = 500M, C = 3e19`, the `lambda = 1.0` law rates 2.0B / 5 epochs and the
paper's 2.5B / 4 epochs within 0.001 nats of each other, and lists the former.

## Figures

The paper's scaling-law figures regenerate from the committed fits into
`figures/`:

```bash
python -m scripts.figures.method_figures        # residual power law, law fit, allocation, Muennighoff residuals
python -m scripts.figures.compare_arms          # standard vs strong weight decay, with the crossover
python -m scripts.figures.wd_sweep_frontiers --budgets 100M 200M 400M   # four-lambda frontiers and crossover table
```

`compare_arms` compares any two arms (`--arm-a`, `--arm-b`, `--label-a`,
`--label-b`); give each comparison its own `--output-dir`.

## Training

Cache an exact-size corpus subset, then train:

```bash
python -m scripts.cache_subsets --dataset fineweb --budgets 400M
./scripts/scaling_study/run_single.sh --model 125m --data 400M --epochs 4
```

`run_sweep.sh` enumerates a phase of the paper's grid and runs each cell through
`run_single.sh`. Every arm uses the same grid; each arm in the run table is
missing a few of its cells, so a full rerun fits a slightly different set of
runs from the paper's.

```bash
./scripts/scaling_study/run_sweep.sh --phase 1                        # single-epoch, 58 runs
./scripts/scaling_study/run_sweep.sh --phase 2                        # multi-epoch, 85 runs
./scripts/scaling_study/run_sweep.sh --phase 1 --weight-decay 1.0     # a weight decay arm
./scripts/scaling_study/run_sweep.sh --phase 2 --dataset fineweb_edu  # FineWeb-Edu replication
./scripts/scaling_study/run_sweep.sh --phase 1 --dry-run              # print commands only
```

Cells run sequentially on one GPU (pick it with `--gpu`). With `--dry-run`,
stdout is the command list, one self-contained cell per line, for running the
cells in parallel with any job runner. The scripts need bash 4 or later.

The trainer's defaults are the paper's hyperparameters: sequence length 512,
effective batch 128 sequences, lr 2e-4 with 1% linear warmup and cosine decay
to 10%, AdamW (0.9, 0.95), weight decay 0.1, bf16, gradient clipping 1.0,
document packing, no early stopping. If a batch does not fit on your GPU, pass
`--grad_accum N` to `run_single.sh` or `run_sweep.sh` to split it into N
micro-batches of 128/N sequences with gradient accumulation; the optimization
is unchanged.

- **Logging.** Runs log to Weights & Biases: run `wandb login` first, or pass
  `--no_wandb` to `run_single.sh` or `run_sweep.sh`.
- **Resuming.** Runs checkpoint at every epoch and resume from the latest
  checkpoint with `--auto_resume`. A finished run keeps only the final model
  (`hf_last/`) and `DONE.json` (final losses, steps and tokens); rerunning it
  does nothing.
- **Validation.** `scripts/cache_subsets.py` shuffles the corpus with a fixed
  seed and holds out 1,000 documents, disjoint from every training subset.
  Validation loss is the mean next-token loss over them, each truncated to the
  sequence length. The first caching run downloads the full `sample-10BT` split
  (tens of GB).

## Tests

```bash
pytest                # ~1 min
pytest --slow         # + full refits, the example, and the figures (~30 min)
```

`tests/test_reproduce.py` checks the paper's prescriptions and crossover
budgets against the committed fits and, with `--slow`, refits every arm from
the run table against them.

## Citation

```bibtex
@inproceedings{
lovelace2026prescriptive,
title={Prescriptive Scaling Laws for Data Constrained Training},
author={Justin Lovelace and Christian Belardi and Srivatsa R Kundurthy and Shriya Sudhakar and Kilian Q Weinberger},
booktitle={Third Conference on Language Modeling},
year={2026},
url={https://arxiv.org/abs/2605.01640}
}
```
