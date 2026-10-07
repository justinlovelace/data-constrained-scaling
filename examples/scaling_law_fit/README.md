# Fitting data-constrained scaling laws — minimal example

A single-file version of the paper's fitting method, with no dependency on the
rest of the repository — just `numpy`, `pandas`, `torch`. The `dcscaling`
library does the same thing (and more); this file is for reading, or for
copying into another project.

- `fit_scaling_laws.py` — the fitter.
- `scaling_data.csv` — the 153 causal-LM training runs of the paper's standard
  study (λ = 0.1, FineWeb), exactly the rows its fits use.

```bash
pip install numpy pandas torch
python fit_scaling_laws.py            # reads ./scaling_data.csv
python fit_scaling_laws.py --csv your_runs.csv
```

## The data (`scaling_data.csv`)

One row per training run:

| column          | meaning                                             |
|-----------------|-----------------------------------------------------|
| `model_size`    | size label (informational only)                     |
| `params`        | model parameter count **N**                          |
| `unique_tokens` | unique-token budget **U_D**                           |
| `epochs`        | passes over the data (repetition **R_D = epochs − 1**) |
| `sweep_phase`   | 1 = launched in the single-epoch sweep, 2 = in the multi-epoch sweep |
| `val_loss`      | validation loss — the fit target                     |

Single-epoch runs sweep model size × data budget; multi-epoch runs repeat a
fixed budget to probe overfitting from repetition. Step 1 fits only the 60
single-epoch runs of the single-epoch sweep (`sweep_phase == 1`); step 2 fits
all 153, which include 12 single-epoch runs launched with the multi-epoch sweep.

The file is `dcscaling.runs.load_arm("standard")` with `params` = `N` (total
parameters) and `unique_tokens` = `U_D`. To fit your own data, provide
`params`, `unique_tokens`, `epochs` and `val_loss`; without `sweep_phase`,
step 1 uses every single-epoch run.

## What it fits

**Step 1 — Chinchilla single-epoch law**:

```
L(N, D) = E + A / N^α + B / D^β
```

**Step 2 — repetition forms** (fit on all runs, with `E, A, α, B, β` locked
from step 1). Writing `D_total = U_D · (1 + R_D)` and
`base = E + A/N^α + B/D_total^β`:

| form | loss | free params |
|------|------|-------------|
| `muennighoff_d`  | `E + A/N^α + B/D'^β`, `D' = U_D·(1 + R*·(1 − e^(−R_D/R*)))` | `R*` |
| `muennighoff_dn` | D' above, plus the same saturating decay applied to effective params `N'` | `R*_D, R*_N` |
| `additive_1p` | `base + P · R_D · (N / U_D)` | `P` |
| `additive_2p` | `base + P · R_D · (N / U_D)^κ` | `P, κ` |
| `additive_4p` | `base + P · R_D^δ · (N / U_D^γ)^κ` | `P, δ, κ, γ` |

The two Muennighoff (2023) forms are the baselines: they model repeated data as
having *diminishing returns*. The paper's additive forms instead count every
token (repeats included) in the data term and add a separate *overfitting
penalty* that grows with model capacity relative to unique data. All three
additive forms reduce exactly to Chinchilla at `R_D = 0`. All fits minimise a
summed Huber loss in log-space via grid search + L-BFGS (see the source — it's
short).

## Expected output

```
Step 1 -- Chinchilla single-epoch law  L(N,D) = E + A/N^a + B/D^b
  E=1.8386  A=217.0200  alpha=0.3001  B=4962.6685  beta=0.4274
  R2=0.997669   Huber=0.000361   (n=60 single-epoch runs)
  ...
  [Additive 4p  P*R_D^d*(N/U_D^g)^k]  P=3.274e-07  delta=1.674  kappa=1.345  gamma=0.6355

  Form                                    #p        R2     adjR2  R2(multi)     Huber
  ----------------------------------------------------------------------------------
  Muennighoff D' (effective data)          1  0.882555  0.881777   0.582535  0.003453
  Muennighoff D'+N' (eff. data+params)     2  0.882735  0.881172   0.583199  0.003452
  Additive 1p  P*R_D*(N/U_D)               1  0.984707  0.984606   0.950247  0.001723
  Additive 2p  P*R_D*(N/U_D)^k             2  0.985553  0.985360   0.953290  0.001706
  Additive 4p  P*R_D^d*(N/U_D^g)^k         4  0.996989  0.996908   0.994457  0.000976
```

`R2(multi)` is R² over the multi-epoch runs only — where the forms actually
diverge. The additive forms fit the repetition regime far better than the
Muennighoff baselines, and the 4-param form is near-perfect (δ ≈ 1.7 > 1 is the
superlinear repetition damage the paper highlights).

These match the paper's standard-study table (four-parameter R² = 0.9970,
R²_multi = 0.9945, Huber 0.000976; δ = 1.675, κ = 1.345, γ = 0.6355), within
the refit tolerance the main README gives. `tests/test_example.py` checks the
agreement.
