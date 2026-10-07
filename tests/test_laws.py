"""The law definitions: one per form, usable from numpy and torch."""

import numpy as np
import pytest
import torch

from dcscaling.laws import FORM_ORDER, Chinchilla, RepetitionLaw, predict_loss

BASE = Chinchilla(E=1.8383, A=216.58, alpha=0.2999, B=4964.42, beta=0.4274)
PARAMS = {
    "muennighoff_d": {"R_star": 7.75},
    "muennighoff_dn": {"R_star_D": 7.77, "R_star_N": 5e5},
    "additive_1p": {"P": 0.02305},
    "additive_2p": {"P": 0.02186, "kappa": 1.051},
    "additive_4p": {"P": 3.271e-7, "delta": 1.675, "kappa": 1.345, "gamma": 0.6355},
}
# lambda=3.0-like parameters: huge P, small delta, negative kappa.
DEGENERATE = {"P": 1.9e7, "delta": 0.53, "kappa": -1.44, "gamma": 0.17}


@pytest.mark.parametrize("form", FORM_ORDER)
def test_torch_matches_numpy(form):
    """One definition serves fitting (torch, with gradients) and prediction (numpy)."""
    N = np.array([25e6, 1.25e8, 5e8]); U = np.array([5e7, 2e8, 4e8]); R = np.array([0.0, 3.0, 15.0])
    want = predict_loss(form, PARAMS[form], BASE, N, U, R)
    tparams = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
               for k, v in PARAMS[form].items()}
    got = predict_loss(form, tparams, BASE.as_torch(torch.float64),
                       *(torch.tensor(a, dtype=torch.float64) for a in (N, U, R)))
    got.sum().backward()
    np.testing.assert_allclose(got.detach().numpy(), want, rtol=1e-12)
    assert all(p.grad is not None for p in tparams.values())


def test_single_epoch_is_exactly_chinchilla():
    N, U_D = np.array([1e6, 2.5e7, 5e8]), np.array([1e10, 1e8, 4e8])
    for form, params in [*PARAMS.items(), ("additive_4p", DEGENERATE)]:
        if form != "muennighoff_dn":
            got = RepetitionLaw(form, BASE, params).predict(N, U_D, 1)
            np.testing.assert_array_equal(got, BASE.predict(N, U_D), err_msg=form)


def test_single_epoch_runs_carry_no_penalty_gradient():
    """Single-epoch rows are in every Phase 2 fit: their penalty gradient must be
    exactly zero and finite (R_D^delta alone gives 0 * log 0 = NaN)."""
    p = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in DEGENERATE.items()}
    one = (torch.tensor([v], dtype=torch.float64) for v in (1e6, 1e10, 0.0))
    predict_loss("additive_4p", p, BASE.as_torch(torch.float64), *one).sum().backward()
    assert all(v.grad.item() == 0.0 for v in p.values())


def test_chinchilla_optimal_spends_the_budget():
    N, D, L = BASE.optimal(1e19)
    assert 6 * N * D == pytest.approx(1e19)
    for scale in (0.8, 1.25):  # the optimum beats nearby splits of the same compute
        assert BASE.predict(N * scale, D / scale) > L
