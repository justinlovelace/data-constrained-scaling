#!/usr/bin/env python3
"""Minimal, self-contained example: fit data-constrained scaling laws.

Companion code for the COLM 2026 paper on data-constrained scaling laws. Given a
single CSV of runs (model size x unique tokens x epochs -> validation loss), this
script:

  1. Fits the Chinchilla single-epoch law            L(N, D) = E + A/N^a + B/D^b
     on the single-epoch runs.
  2. Locks (E, A, a, B, b) and fits five repetition-decay forms on all runs:
        - two Muennighoff (2023) baselines: effective-data D' and D'+N'
        - the paper's three additive-penalty forms (1, 2 and 4 free parameters)
     and reports R^2 and the fitting (Huber) loss for each.

Everything (loss, optimizer, forms) is inlined -- the only dependencies are
numpy, pandas and torch. No repo imports, so it zips-and-runs anywhere.

Usage:
    python fit_scaling_laws.py                 # uses ./scaling_data.csv
    python fit_scaling_laws.py --csv mydata.csv

Expected CSV columns:
    params         total parameter count N
    unique_tokens  unique-token budget U_D
    epochs         number of passes (repetition R_D = epochs - 1)
    val_loss       validation loss (the fit target)
    sweep_phase    optional; if present, step 1 uses only single-epoch runs with
                   sweep_phase == 1 (the paper's Phase 1 set)
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Fitting objective and goodness-of-fit metrics
# ---------------------------------------------------------------------------

def huber_log_loss(y_pred, y_true, delta=1e-3):
    """Huber loss in log-space, summed over points -- the fit objective.

    Working in log-space makes the fit scale-invariant across loss magnitudes;
    the tiny delta keeps it robust (nearly L1) on log-residuals.
    """
    log_pred = torch.log(y_pred + 1e-8)
    log_true = torch.log(y_true + 1e-8)
    return torch.nn.functional.huber_loss(log_pred, log_true, reduction="sum", delta=delta)


def r_squared(y_true, y_pred):
    """Coefficient of determination, computed on raw (not log) loss values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def adj_r_squared(r2, n_data, n_params):
    """Adjusted R^2, penalising free parameters."""
    return 1.0 - (1.0 - r2) * (n_data - 1) / (n_data - n_params - 1)


# ---------------------------------------------------------------------------
# Grid-search + L-BFGS driver
#
# All scaling-law parameters that must stay positive (E, A, alpha, B, beta, P,
# R*) are stored in log-space so the optimiser is unconstrained. We sweep a grid
# of initialisations and keep the one that reaches the lowest Huber loss, because
# these losses are non-convex and a single start can land in a poor local optimum.
# ---------------------------------------------------------------------------

def _grid_fit(make_model, init_grid, X, y, max_iter):
    """Fit ``make_model(*init)`` from every init in the grid; keep the best."""
    best_loss, best_model = float("inf"), None
    for init in init_grid:
        model = make_model(*init)
        opt = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=max_iter,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = huber_log_loss(model(X), y)
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except RuntimeError as e:
            # Newer torch raises when a line-search step overflows float32
            # (older torch gives inf): the start diverged, so skip it.
            if "cannot be converted to type float without overflow" not in str(e):
                raise
            continue
        final = closure().item()
        if np.isfinite(final) and final < best_loss:  # a start that diverged is skipped
            best_loss, best_model = final, model
    return best_model, best_loss


# ---------------------------------------------------------------------------
# 1. Chinchilla single-epoch law:  L(N, D) = E + A / N^alpha + B / D^beta
# ---------------------------------------------------------------------------

class Chinchilla(nn.Module):
    def __init__(self, E, A, alpha, B, beta):
        super().__init__()
        self.logE = nn.Parameter(torch.tensor(np.log(E), dtype=torch.float32))
        self.logA = nn.Parameter(torch.tensor(np.log(A), dtype=torch.float32))
        self.logalpha = nn.Parameter(torch.tensor(np.log(alpha), dtype=torch.float32))
        self.logB = nn.Parameter(torch.tensor(np.log(B), dtype=torch.float32))
        self.logbeta = nn.Parameter(torch.tensor(np.log(beta), dtype=torch.float32))

    def get_params(self):
        return (torch.exp(self.logE), torch.exp(self.logA), torch.exp(self.logalpha),
                torch.exp(self.logB), torch.exp(self.logbeta))

    def forward(self, x):
        E, A, alpha, B, beta = self.get_params()
        N, D = x[:, 0], x[:, 1]
        return E + A * torch.pow(N, -alpha) + B * torch.pow(D, -beta)


def chinchilla_predict(N, D, cp):
    return cp["E"] + cp["A"] * np.power(N, -cp["alpha"]) + cp["B"] * np.power(D, -cp["beta"])


def fit_chinchilla(N, D, loss):
    """Fit the 5-parameter Chinchilla law via grid search + L-BFGS."""
    X = torch.tensor(np.column_stack([N, D]), dtype=torch.float32)
    y = torch.tensor(loss, dtype=torch.float32)

    grid = [(E0, A0, al0, B0, be0)
            for E0 in (1.5, 2.0, 2.5, 3.0)
            for A0 in (1.0, 10.0, 100.0)
            for al0 in (0.3, 0.5, 0.7)
            for B0 in (1.0, 10.0, 100.0)
            for be0 in (0.3, 0.5, 0.7)]

    model, huber = _grid_fit(Chinchilla, grid, X, y, max_iter=200)
    if model is None:
        raise RuntimeError("Chinchilla fit failed for every initialisation")
    E, A, alpha, B, beta = (p.item() for p in model.get_params())
    cp = {"E": E, "A": A, "alpha": alpha, "B": B, "beta": beta}

    y_pred = chinchilla_predict(N, D, cp)
    return cp, {"huber": huber, "r2": r_squared(loss, y_pred),
                "adj_r2": adj_r_squared(r_squared(loss, y_pred), len(loss), 5)}


# ---------------------------------------------------------------------------
# 2. Repetition-decay forms
#
# With unique budget U_D and R_D = epochs - 1 extra repetitions, the total
# tokens processed is D_total = U_D * (1 + R_D). Two families model the damage
# of repeating data. All lock the Chinchilla parameters (E, A, alpha, B, beta)
# from step 1; the additive forms reduce exactly to Chinchilla at R_D = 0.
#
#  (a) Muennighoff et al. (2023) baselines -- diminishing *returns* on repeats:
#        D' = U_D * (1 + R* * (1 - exp(-R_D / R*)))         [muennighoff_d,  1 param]
#        D'+N' additionally decays effective params N'      [muennighoff_dn, 2]
#
#  (b) This paper -- an additive overfitting *penalty* on top of Chinchilla with
#      all tokens (repeats included) counted in the data term:
#        base = E + A/N^a + B/(U_D*(1+R_D))^b
#        base + P * R_D * (N/U_D)                            [additive_1p: P]
#        base + P * R_D * (N/U_D)^kappa                      [additive_2p: P, kappa]
#        base + P * R_D^delta * (N/U_D^gamma)^kappa          [additive_4p: P, d, k, g]
# ---------------------------------------------------------------------------

def _effective_data_np(U_D, R_D, R_star):
    return U_D * (1.0 + R_star * (1.0 - np.exp(-R_D / R_star)))


def _effective_data_torch(U_D, R_D, R_star):
    return U_D * (1.0 + R_star * (1.0 - torch.exp(-R_D / R_star)))


def _compute_U_N_np(U_D, A, alpha, B, beta):
    """Chinchilla compute-optimal model size for budget U_D."""
    return (alpha * A / (beta * B)) ** (1.0 / alpha) * np.power(U_D, beta / alpha)


def _compute_U_N_torch(U_D, A, alpha, B, beta):
    return (alpha * A / (beta * B)) ** (1.0 / alpha) * torch.pow(U_D, beta / alpha)


class _LockedBase(nn.Module):
    """Base class that registers the locked Chinchilla params as buffers."""

    def __init__(self, cp):
        super().__init__()
        for name in ("E", "A", "alpha", "B", "beta"):
            self.register_buffer(name, torch.tensor(cp[name], dtype=torch.float32))


class ExponentialDecay(_LockedBase):
    """Muennighoff D': effective data D' plugged into Chinchilla. [R*]"""

    def __init__(self, R_star, cp):
        super().__init__(cp)
        self.logR = nn.Parameter(torch.tensor(np.log(R_star), dtype=torch.float32))

    def forward(self, x):
        N, U_D, R_D = x[:, 0], x[:, 1], x[:, 2]
        D_eff = _effective_data_torch(U_D, R_D, torch.exp(self.logR))
        return self.E + self.A * torch.pow(N, -self.alpha) + self.B * torch.pow(D_eff, -self.beta)


class EffectiveParams(_LockedBase):
    """Muennighoff D'+N': effective data *and* effective params. [R*_D, R*_N]"""

    def __init__(self, R_star_D, R_star_N, cp):
        super().__init__(cp)
        self.logRD = nn.Parameter(torch.tensor(np.log(R_star_D), dtype=torch.float32))
        self.logRN = nn.Parameter(torch.tensor(np.log(R_star_N), dtype=torch.float32))

    def forward(self, x):
        N, U_D, R_D = x[:, 0], x[:, 1], x[:, 2]
        R_star_D, R_star_N = torch.exp(self.logRD), torch.exp(self.logRN)
        D_eff = _effective_data_torch(U_D, R_D, R_star_D)
        U_N = torch.minimum(N, _compute_U_N_torch(U_D, self.A, self.alpha, self.B, self.beta))
        R_N = torch.clamp(N / U_N - 1.0, min=0.0)
        N_eff = U_N * (1.0 + R_star_N * (1.0 - torch.exp(-R_N / R_star_N)))
        return self.E + self.A * torch.pow(N_eff, -self.alpha) + self.B * torch.pow(D_eff, -self.beta)


class _AdditivePenalty(_LockedBase):
    """Shared base term for the additive-penalty family."""

    def base(self, N, U_D, R_D):
        D_total = U_D * (1.0 + R_D)
        return self.E + self.A * torch.pow(N, -self.alpha) + self.B * torch.pow(D_total, -self.beta)


class FixedLinearRatio(_AdditivePenalty):
    """base + P * R_D * (N / U_D). [P]"""

    def __init__(self, P, cp):
        super().__init__(cp)
        self.logP = nn.Parameter(torch.tensor(np.log(P), dtype=torch.float32))

    def forward(self, x):
        N, U_D, R_D = x[:, 0], x[:, 1], x[:, 2]
        return self.base(N, U_D, R_D) + torch.exp(self.logP) * R_D * (N / U_D)


class PowerKappaRatio(_AdditivePenalty):
    """base + P * R_D * (N / U_D)^kappa. [P, kappa]"""

    def __init__(self, P, kappa, cp):
        super().__init__(cp)
        self.logP = nn.Parameter(torch.tensor(np.log(P), dtype=torch.float32))
        self.kappa = nn.Parameter(torch.tensor(kappa, dtype=torch.float32))

    def forward(self, x):
        N, U_D, R_D = x[:, 0], x[:, 1], x[:, 2]
        return self.base(N, U_D, R_D) + torch.exp(self.logP) * R_D * torch.pow(N / U_D, self.kappa)


class PowerRatio(_AdditivePenalty):
    """base + P * R_D^delta * (N / U_D^gamma)^kappa. [P, delta, kappa, gamma]"""

    def __init__(self, P, delta, kappa, gamma, cp):
        super().__init__(cp)
        self.logP = nn.Parameter(torch.tensor(np.log(P), dtype=torch.float32))
        self.delta = nn.Parameter(torch.tensor(delta, dtype=torch.float32))
        self.kappa = nn.Parameter(torch.tensor(kappa, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=torch.float32))

    def forward(self, x):
        N, U_D, R_D = x[:, 0], x[:, 1], x[:, 2]
        ratio = N / torch.pow(U_D, self.gamma)
        # Exactly zero at R_D = 0. The floor keeps R_D^delta's gradient finite
        # there: a NaN in the masked-out branch would still poison the mask.
        penalty = (torch.exp(self.logP) * torch.pow(R_D.clamp(min=1e-12), self.delta)
                   * torch.pow(ratio, self.kappa))
        return self.base(N, U_D, R_D) + torch.where(R_D > 0, penalty, 0.0)


def predict_form(form, params, N, U_D, R_D, cp):
    """Numpy prediction for a fitted form (used for R^2)."""
    base = chinchilla_predict(N, U_D * (1.0 + R_D), cp)

    if form == "muennighoff_d":
        D_eff = _effective_data_np(U_D, R_D, params["R_star"])
        return chinchilla_predict(N, D_eff, cp)
    if form == "muennighoff_dn":
        D_eff = _effective_data_np(U_D, R_D, params["R_star_D"])
        U_N = np.minimum(N, _compute_U_N_np(U_D, cp["A"], cp["alpha"], cp["B"], cp["beta"]))
        R_N = np.maximum(0.0, N / U_N - 1.0)
        rn = params["R_star_N"]
        N_eff = U_N * (1.0 + rn * (1.0 - np.exp(-R_N / rn)))
        return chinchilla_predict(N_eff, D_eff, cp)
    if form == "additive_1p":
        return base + params["P"] * R_D * (N / U_D)
    if form == "additive_2p":
        return base + params["P"] * R_D * np.power(N / U_D, params["kappa"])
    if form == "additive_4p":
        ratio = N / np.power(U_D, params["gamma"])
        penalty = (params["P"] * np.power(np.maximum(R_D, 1e-12), params["delta"])
                   * np.power(ratio, params["kappa"]))
        return base + np.where(R_D > 0, penalty, 0.0)
    raise ValueError(f"Unknown form: {form}")


# Registry: form -> (label, torch class, ordered param names, init grid).
FORMS = {
    "muennighoff_d": (
        "Muennighoff D' (effective data)", ExponentialDecay, ["R_star"],
        [(r,) for r in (0.1, 0.5, 1, 2, 5, 10, 20, 50, 100)],
    ),
    "muennighoff_dn": (
        "Muennighoff D'+N' (eff. data+params)", EffectiveParams, ["R_star_D", "R_star_N"],
        [(rd, rn) for rd in (0.5, 2, 5, 10, 20, 50) for rn in (0.5, 2, 5, 10, 20, 50)],
    ),
    "additive_1p": (
        "Additive 1p  P*R_D*(N/U_D)", FixedLinearRatio, ["P"],
        [(p,) for p in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0)],
    ),
    "additive_2p": (
        "Additive 2p  P*R_D*(N/U_D)^k", PowerKappaRatio, ["P", "kappa"],
        [(p, k) for p in (1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0)
         for k in (0.2, 0.3, 0.5, 0.7, 1.0, 1.3)],
    ),
    "additive_4p": (
        "Additive 4p  P*R_D^d*(N/U_D^g)^k", PowerRatio, ["P", "delta", "kappa", "gamma"],
        [(p, d, k, g) for p in (1e-8, 1e-6, 1e-4, 1e-2, 1.0)
         for d in (0.5, 0.75, 1.0, 1.5)
         for k in (0.3, 0.5, 0.7, 1.0)
         for g in (0.3, 0.5, 0.7, 1.0)],
    ),
}

# Fit order: baselines first, then the paper's complexity ladder.
FORM_ORDER = ["muennighoff_d", "muennighoff_dn", "additive_1p", "additive_2p", "additive_4p"]

# Parameters stored in log space, and the attribute holding each log.
_LOG_ATTR = {"P": "logP", "R_star": "logR", "R_star_D": "logRD", "R_star_N": "logRN"}


def fit_form(form, N, U_D, R_D, loss, cp):
    """Fit one repetition-decay form with the Chinchilla params locked."""
    label, model_cls, param_names, grid = FORMS[form]
    X = torch.tensor(np.column_stack([N, U_D, R_D]), dtype=torch.float32)
    y = torch.tensor(loss, dtype=torch.float32)

    model, huber = _grid_fit(lambda *init: model_cls(*init, cp), grid, X, y, max_iter=500)
    if model is None:
        raise RuntimeError(f"Fit failed for every initialisation of '{form}'")

    params = {name: (torch.exp(getattr(model, _LOG_ATTR[name])) if name in _LOG_ATTR
                     else getattr(model, name)).item()
              for name in param_names}
    y_pred = predict_form(form, params, N, U_D, R_D, cp)
    multi = R_D > 0
    return {
        "label": label,
        "params": params,
        "n_params": len(param_names),
        "huber": huber,
        "r2": r_squared(loss, y_pred),
        "adj_r2": adj_r_squared(r_squared(loss, y_pred), len(loss), len(param_names)),
        "r2_multi": r_squared(loss[multi], y_pred[multi]) if multi.sum() > 1 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(csv_path):
    """Fit both steps to the runs in ``csv_path``: returns (Chinchilla params,
    {form: result}).

    Step 1 uses the single-epoch runs. If the CSV has a ``sweep_phase`` column
    (as the bundled data does), only those launched in the single-epoch sweep
    (sweep_phase == 1) are used, which is exactly the paper's Phase 1 set.
    """
    df = pd.read_csv(csv_path)
    N = df["params"].to_numpy(dtype=float)
    U_D = df["unique_tokens"].to_numpy(dtype=float)
    R_D = df["epochs"].to_numpy(dtype=float) - 1.0
    loss = df["val_loss"].to_numpy(dtype=float)
    phase1 = R_D == 0
    if "sweep_phase" in df.columns:
        phase1 &= df["sweep_phase"].to_numpy() == 1

    cp, cstats = fit_chinchilla(N[phase1], U_D[phase1], loss[phase1])
    cp_stats = {**cstats, "n": int(phase1.sum())}
    results = {form: fit_form(form, N, U_D, R_D, loss, cp) for form in FORM_ORDER}
    return {**cp, "_stats": cp_stats}, results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit data-constrained scaling laws")
    default_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scaling_data.csv")
    ap.add_argument("--csv", default=default_csv, help="Input CSV (default: ./scaling_data.csv)")
    args = ap.parse_args(argv)

    cp, results = run(args.csv)
    stats = cp.pop("_stats")
    print("=" * 68)
    print("Step 1 -- Chinchilla single-epoch law  L(N,D) = E + A/N^a + B/D^b")
    print("=" * 68)
    print(f"  E={cp['E']:.4f}  A={cp['A']:.4f}  alpha={cp['alpha']:.4f}  "
          f"B={cp['B']:.4f}  beta={cp['beta']:.4f}")
    print(f"  R2={stats['r2']:.6f}   Huber={stats['huber']:.6f}   (n={stats['n']} single-epoch runs)\n")

    print("=" * 68)
    print("Step 2 -- Repetition-decay forms (Chinchilla params locked)")
    print("=" * 68)
    for form in FORM_ORDER:
        r = results[form]
        pstr = "  ".join(f"{k}={v:.4g}" for k, v in r["params"].items())
        print(f"  [{r['label']}]  {pstr}")

    print("\n" + "=" * 84)
    print(f"  {'Form':<38s} {'#p':>3s} {'R2':>9s} {'adjR2':>9s} {'R2(multi)':>10s} {'Huber':>9s}")
    print("  " + "-" * 82)
    for form in FORM_ORDER:
        r = results[form]
        print(f"  {r['label']:<38s} {r['n_params']:>3d} {r['r2']:>9.6f} "
              f"{r['adj_r2']:>9.6f} {r['r2_multi']:>10.6f} {r['huber']:>9.6f}")
    print("=" * 84)
    print("\nR2(multi) is R^2 over multi-epoch runs only -- where the forms actually differ.")
    print("Lower Huber = better fit; the 4-param form should dominate.")


if __name__ == "__main__":
    main()
