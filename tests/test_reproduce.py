"""The committed fits give the paper's numbers, and refitting data/runs.csv
reproduces the committed fits."""

import numpy as np
import pytest

from dcscaling import allocate, fit
from dcscaling.laws import FORM_ORDER
from dcscaling.runs import (
    ARMS, chinchilla_path, load_arm, load_chinchilla, load_chinchilla_params, load_law,
    load_repetition_results, phase1_rows, repetition_path,
)


def test_paper_validation_configs():
    """tab:held_out_validation and the lambda=0.1 rows of tab:wd_validation."""
    def cfg(arm, form, U_D, C):
        _, N, ep = allocate.optimal_epochs(load_law(arm, form), C, U_D)
        return round(N / 1e6), ep
    assert cfg("standard", "chinchilla", 250e6, 5e18) == (278, 12)
    assert cfg("standard", "muennighoff_dn", 250e6, 5e18) == (476, 7)
    assert cfg("standard", "additive_4p", 250e6, 5e18) == (667, 5)
    assert cfg("standard", "additive_4p", 500e6, 1e19) == (667, 5)
    assert cfg("standard", "additive_4p", 500e6, 2e19) == (2222, 3)
    assert cfg("standard", "additive_4p", 250e6, 1e19) == (3333, 2)
    assert cfg("wd1.0", "additive_4p", 250e6, 5e18) == (556, 6)


def test_weight_decay_crossover():
    """Strong weight decay overtakes the standard setting at C ~ 3.2e18 (Fig. 6)."""
    got = allocate.crossover(load_law("standard", "additive_4p"), load_law("wd1.0", "additive_4p"),
                             U_D=250e6, C_range=np.logspace(15, 21, 800), window=(1e18, 2e19))
    assert f"{got:.1e}" == "3.2e+18"


def test_four_lambda_crossovers():
    """tab:wd_sweep_crossover, to the paper's two significant figures."""
    paper = {
        100e6: [(0.1, 0.5, "3.5e+17"), (0.5, 1.0, "1.1e+18"), (1.0, 3.0, "3.0e+18")],
        200e6: [(0.1, 0.5, "9.0e+17"), (0.5, 1.0, "3.8e+18"), (1.0, 3.0, "1.6e+19")],
        400e6: [(0.1, 0.5, "2.7e+18"), (0.5, 1.0, "1.4e+19")],
    }
    laws = {wd: load_law(f"wd{wd:.1f}", "additive_4p") for wd in (0.1, 0.5, 1.0, 3.0)}
    for U_D, want in paper.items():
        got = allocate.transitions(laws, np.logspace(16, 21, 1500), U_D)
        assert [(a, b, f"{c:.1e}") for a, b, c in got] == want, U_D


# Refits run multi-start L-BFGS in float32, so they differ slightly across
# machines; these are the tolerances the README states. The D-hat/N-hat
# baseline and the lambda=3.0 two-parameter fit are not determined by the
# data: their parameters can land far apart at the same Huber loss, so only
# the loss is compared.
UNIDENTIFIED = {(arm, "muennighoff_dn") for arm in ARMS} | {("wd3.0", "additive_2p")}


@pytest.mark.slow
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_refit_reproduces_the_committed_fits(arm):
    df = load_arm(arm)
    p1 = fit.fit_chinchilla(phase1_rows(df)).base
    want = load_chinchilla_params(chinchilla_path(arm))["params"]
    for k in ("E", "alpha", "beta"):
        assert getattr(p1, k) == pytest.approx(want[k], abs=1e-3), k
    for k in ("A", "B"):
        assert getattr(p1, k) == pytest.approx(want[k], rel=1e-2), k

    committed = load_repetition_results(repetition_path(arm))
    base = load_chinchilla(arm)
    for form in FORM_ORDER:
        got, want = fit.fit_repetition(form, df, base), committed[form]
        if (arm, form) in UNIDENTIFIED:
            assert got.huber_loss <= want["huber_loss"] * 1.01, form
            continue
        for k, v in want["params"].items():
            assert got.law.params[k] == pytest.approx(v, rel=2e-2), (form, k)
        assert got.huber_loss == pytest.approx(want["huber_loss"], rel=1e-5), form
        assert got.r_squared_multi == pytest.approx(want["r_squared_multi"], abs=1e-4), form
