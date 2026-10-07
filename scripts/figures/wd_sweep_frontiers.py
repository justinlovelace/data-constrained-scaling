#!/usr/bin/env python3
"""Compute-optimal loss frontiers across the four-λ weight-decay sweep
(frontiers_4lambda, and the crossover table of the weight-decay appendix).

For each unique data budget U_D and compute budget C, the compute-optimal loss
is the minimum of the four-parameter law over epoch counts, with model size
pinned by N = C / (6 · U_D · epochs). Sweeping C and taking the argmin over λ
gives the optimal-λ schedule; the compute budgets where that argmin changes are
the crossover budgets C^×. The same sweep produces the figure and the printed
table, so the two agree by construction.

Usage:
    python -m scripts.figures.wd_sweep_frontiers
    python -m scripts.figures.wd_sweep_frontiers --budgets 100M 200M 400M
"""

import argparse
import functools

import numpy as np
import pandas as pd

from dcscaling import allocate
from dcscaling.constants import DATA_BUDGET_TOKENS, WD_SWEEP
from dcscaling.runs import load_law, load_runs, wd_tag
from scripts.figures._style import plt, save, setup_style

XMIN = 3e16          # left edge of every panel
MIN_N = 1e6          # smallest model the optimizer may pick


@functools.lru_cache(maxsize=None)
def _all_runs():
    """Every run of the standard study and the three weight-decay arms."""
    return pd.concat([load_runs("standard")] +
                     [load_runs("wd_sweep", wd) for wd in (0.5, 1.0, 3.0)],
                     ignore_index=True)


def empirical_ceiling(budget):
    """Largest training FLOP budget any run at this U_D actually used."""
    df = _all_runs()
    df = df[df.budget == budget]
    if df.empty:
        raise SystemExit(f"No runs at U_D={budget}; cannot bound the panel.")
    return float((6 * df.N * df.U_D * df.epochs).max())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", nargs="+", default=["100M", "200M"],
                        help="Unique data budgets to panel over. The paper's crossover "
                             "table uses 100M 200M 400M; its figure plots the first two.")
    parser.add_argument("--output-dir", default="figures/wd_sweep")
    parser.add_argument("--name", default="frontiers_4lambda")
    args = parser.parse_args(argv)

    for budget in args.budgets:
        if budget not in DATA_BUDGET_TOKENS:
            raise SystemExit(
                f"Unknown budget {budget!r}; known: {sorted(DATA_BUDGET_TOKENS)}")

    laws = {e["wd"]: load_law(wd_tag(e["wd"]), "additive_4p") for e in WD_SWEEP}
    lams = list(laws)
    C_range = np.logspace(16, 21, 1500)

    setup_style()
    fig, axes = plt.subplots(1, len(args.budgets),
                             figsize=(2.6 * len(args.budgets) + 0.6, 2.3), sharey=False)
    axes = np.atleast_1d(axes)

    print("\nCrossover budgets C^x  (optimal-lambda transitions; "
          "+ marks a crossover beyond the largest compute any run at that U_D reached)")
    print(f"{'transition':<28}" + "".join(f"{b:>12}" for b in args.budgets))
    rows = {}

    for ax, budget in zip(axes, args.budgets):
        U_D = DATA_BUDGET_TOKENS[budget]
        losses = {lam: allocate.frontier(law, C_range, U_D, MIN_N) for lam, law in laws.items()}

        for entry in WD_SWEEP:
            ax.plot(C_range, losses[entry["wd"]], color=entry["color"],
                    linestyle=entry["style"], linewidth=1.3, label=entry["label"])

        for from_lam, to_lam, C in allocate.transitions(laws, C_range, U_D, MIN_N):
            if to_lam in rows and budget in rows[to_lam]:
                raise SystemExit(
                    f"U_D={budget}: lambda={to_lam:g} becomes optimal twice "
                    f"(again at C={C:.2e}); the frontier is not monotone in lambda.")
            rows.setdefault(to_lam, {})[budget] = (from_lam, C)
            if C <= empirical_ceiling(budget):
                ax.axvline(C, color="0.75", linewidth=0.5, zorder=0)

        # Stop at the largest compute budget any run at this U_D reached, so the
        # panel shows only the region our data actually covers.
        xmax = empirical_ceiling(budget)
        ax.set_xscale("log")
        ax.set_xlim(XMIN, xmax)
        ax.set_xlabel("Compute $C$ (FLOPs)")
        ax.set_title(rf"$U_D = {budget.replace('M', '$M').replace('B', '$B')}")
        # Frontiers only separate in the repetition-limited tail; the low-compute
        # end is single-epoch and identical, so clip to where the curves differ.
        window = (C_range >= XMIN) & (C_range <= xmax)
        finite = np.concatenate(
            [losses[lam][window][np.isfinite(losses[lam][window])] for lam in lams])
        ax.set_ylim(finite.min() - 0.03, np.percentile(finite, 88))

    axes[0].set_ylabel("Compute-optimal loss")
    axes[-1].legend(loc="upper right")

    for lam in lams:
        cells = rows.get(lam, {})
        if not cells:
            continue
        froms = sorted({f for f, _ in cells.values()})
        label = f"-> lambda={lam:g} (from {','.join(f'{f:g}' for f in froms)})"
        print(f"{label:<28}" + "".join(
            f"{cells[b][1]:>11.2e}{'+' if cells[b][1] > empirical_ceiling(b) else ' '}"
            if b in cells else f"{'--':>12}"
            for b in args.budgets))

    save(fig, args.output_dir, args.name)


if __name__ == "__main__":
    main()
