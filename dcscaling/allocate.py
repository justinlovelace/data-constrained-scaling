"""Compute-optimal allocation under a unique-data limit.

Training compute is C = 6 N D with D = U_D * epochs, so at fixed C and U_D the
only choice is the epoch count; N follows. These functions pick it.

    optimal_epochs      whole epochs, as the paper chose its validation configs
    optimal_allocation  continuous epochs, as the paper's frontier figures do
    frontier            compute-optimal loss over a range of compute budgets
    crossover           where one law's frontier overtakes another's
    transitions         where the best of several laws changes

``RepetitionLaw.base.optimal`` gives the unconstrained Chinchilla optimum.
"""

import numpy as np
from scipy.optimize import minimize_scalar


def optimal_epochs(law, C, U_D, max_epochs=100, min_N=1e4):
    """Best whole number of epochs at compute C: (loss, N, epochs).

    Returns (inf, None, None) if even one epoch needs a model below ``min_N``.
    """
    best = (float("inf"), None, None)
    for ep in range(1, max_epochs + 1):
        N = C / (6 * ep * U_D)
        if N < min_N:
            break
        loss = float(law.predict(N, U_D, ep))
        if loss < best[0]:
            best = (loss, N, ep)
    return best


def optimal_allocation(law, C, U_D, min_N=1e6):
    """Best epoch count (continuous, >= 1) at compute C: (loss, N, epochs).

    Returns (nan, None, None) if one epoch would need a model below ``min_N``.
    """
    max_ep = C / (6 * min_N * U_D)
    if max_ep < 1:
        return float("nan"), None, None
    res = minimize_scalar(lambda ep: law.predict(C / (6 * ep * U_D), U_D, ep),
                          bounds=(1, max_ep), method="bounded")
    return float(res.fun), C / (6 * res.x * U_D), float(res.x)


def frontier(law, C_range, U_D, min_N=1e6):
    """Compute-optimal loss at each budget in ``C_range`` (nan where infeasible)."""
    return np.array([optimal_allocation(law, C, U_D, min_N)[0] for C in C_range])


def crossover(law_a, law_b, U_D, C_range, window=None, min_N=1e6):
    """First compute budget at which the two frontiers cross, interpolated in
    log C between grid points; None if they do not cross within ``window``.

    Outside the budgets that matter the epoch bound can pin both optimizers at
    one epoch, where a sign change is an artifact of the grid; ``window``
    restricts the search to (C_lo, C_hi).
    """
    C_range = np.asarray(C_range, dtype=float)
    La, Lb = frontier(law_a, C_range, U_D, min_N), frontier(law_b, C_range, U_D, min_N)
    ok = np.isfinite(La) & np.isfinite(Lb)
    if window is not None:
        ok &= (C_range >= window[0]) & (C_range <= window[1])
    gap, C = La[ok] - Lb[ok], C_range[ok]
    change = np.where(np.diff(np.sign(gap)))[0]
    if len(change) == 0:
        return None
    i = change[0]
    frac = -gap[i] / (gap[i + 1] - gap[i])
    return float(np.exp(np.log(C[i]) * (1 - frac) + np.log(C[i + 1]) * frac))


def transitions(laws, C_range, U_D, min_N=1e6):
    """Where the lowest-loss law changes as compute grows.

    ``laws`` maps a label (e.g. a weight decay) to a law. Returns
    [(from_label, to_label, C)], with C the first grid budget at which
    ``to_label`` is best.
    """
    labels = list(laws)
    stacked = np.vstack([frontier(laws[k], C_range, U_D, min_N) for k in labels])
    valid = ~np.all(np.isnan(stacked), axis=0)
    best = np.full(stacked.shape[1], -1)
    best[valid] = np.nanargmin(np.where(np.isnan(stacked[:, valid]), np.inf, stacked[:, valid]),
                               axis=0)
    out, prev = [], None
    for i, b in enumerate(best):
        if not valid[i]:
            continue
        if prev is not None and b != prev:
            out.append((labels[prev], labels[b], float(C_range[i])))
        prev = b
    return out
