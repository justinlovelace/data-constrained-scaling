#!/usr/bin/env python3
"""Compare the fits of two arms (default: standard vs strong weight decay).

Figures:
  chinchilla_optimal    — single-epoch compute-optimal frontier and the allocation
                          each arm recommends (wd_chinchilla_optimal)
  decomposition_data    — fitted penalty coefficient P per arm, beside the loss
                          decomposition for one (model, U_D) cell
  allocation_comparison — allocation frontiers and compute-optimal loss per arm,
                          with the compute budget at which they cross over
  param_table           — parameter comparison table (stdout)

Usage:
    python -m scripts.figures.compare_arms                       # standard vs wd1.0
    python -m scripts.figures.compare_arms --figures allocation_comparison
    python -m scripts.figures.compare_arms --arm-a standard --arm-b fineweb_edu \\
        --label-a FineWeb --label-b FineWeb-Edu --output-dir figures/fwedu_comparison
"""

import argparse
from dataclasses import dataclass

import matplotlib.lines as mlines
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

from dcscaling import allocate
from dcscaling.constants import MODEL_PARAMS
from dcscaling.runs import (
    ARMS, chinchilla_path, load_arm, load_chinchilla_params, load_law, load_repetition_results,
    repetition_path,
)
from scripts.figures._style import TEXTWIDTH, fmt_tokens, plt, save, setup_style

COLORS = ("#4477AA", "#EE6677")
ALLOC_COLORS = {("a", "chinchilla"): "#4477AA", ("a", "additive_4p"): "#222288",
                ("b", "chinchilla"): "#EE6677", ("b", "additive_4p"): "#AA2244"}
ALLOC_STYLES = {"chinchilla": {"linestyle": "--", "linewidth": 1.2},
                "additive_4p": {"linestyle": "-", "linewidth": 1.6}}


@dataclass
class Arm:
    key: str             # "a" or "b"
    name: str            # arm name in dcscaling.runs.ARMS
    label: str           # display label
    wd: float
    color: str
    style: dict

    def title(self, show_lambda):
        # Plain float formatting -- the paper writes lambda=1.0, not lambda=1.
        return rf"{self.label} ($\lambda={self.wd}$)" if show_lambda else self.label


def _arms(args):
    a = Arm("a", args.arm_a, args.label_a, ARMS[args.arm_a]["weight_decay"], COLORS[0],
            {"linestyle": "-", "linewidth": 1.6})
    b = Arm("b", args.arm_b, args.label_b, ARMS[args.arm_b]["weight_decay"], COLORS[1],
            {"linestyle": "--", "linewidth": 1.4})
    return a, b


# ============================================================
# chinchilla_optimal: single-epoch compute-optimal frontier per arm
# ============================================================

def plot_chinchilla_optimal(arms, laws, show_lambda, output_dir):
    """2-panel: L*(C) and N* vs D* allocation for both Chinchilla laws."""
    C_range = np.logspace(15, 22, 500)
    fig, (ax_loss, ax_alloc) = plt.subplots(1, 2, figsize=(TEXTWIDTH, TEXTWIDTH * 0.32))

    alloc = {}
    for arm in arms:
        N, D, L = (np.array(v) for v in zip(*(laws[arm.key].base.optimal(C) for C in C_range)))
        alloc[arm.key] = (D, N)
        ax_loss.plot(C_range, L, color=arm.color, label=arm.title(show_lambda), **arm.style)
        ax_alloc.plot(D, N, color=arm.color, label=arm.title(show_lambda), **arm.style)
        for C_mark in [1e17, 1e18, 1e19, 1e20, 1e21]:
            idx = np.argmin(np.abs(C_range - C_mark))
            ax_alloc.scatter([D[idx]], [N[idx]], color=arm.color, s=16, zorder=4,
                             edgecolors="white", linewidths=0.3)

    ax_loss.set(xscale="log", xlabel="Compute $C$ (FLOPs)", ylabel="Optimal loss",
                title="Compute-optimal loss")
    ax_loss.legend(fontsize=6.5, handlelength=2.0)
    ax_loss.grid(True, alpha=0.2)
    ax_alloc.set(xscale="log", yscale="log", xlabel="Optimal tokens", ylabel="Optimal params",
                 title="Compute-optimal allocation")
    ax_alloc.grid(True, alpha=0.2)

    all_D = np.concatenate([v[0] for v in alloc.values()])
    all_N = np.concatenate([v[1] for v in alloc.values()])
    d_lo, d_hi = all_D.min() / 3, all_D.max() * 3
    n_lo, n_hi = all_N.min() / 3, all_N.max() * 3
    ax_alloc.set_xlim(d_lo, d_hi)
    ax_alloc.set_ylim(n_lo, n_hi)
    # Iso-compute lines clipped to the visible area, labelled at their top-left end
    for C_ref in [1e17, 1e18, 1e19, 1e20, 1e21]:
        D_line = np.logspace(np.log10(d_lo), np.log10(d_hi), 50)
        N_line = C_ref / (6 * D_line)
        mask = (N_line >= n_lo) & (N_line <= n_hi)
        if mask.any():
            ax_alloc.plot(D_line[mask], N_line[mask], color="0.8", linewidth=0.5,
                          linestyle=":", zorder=1)
            ax_alloc.text(D_line[mask][0], N_line[mask][0] * 1.4,
                          rf"$10^{{{int(np.log10(C_ref))}}}$", fontsize=5.5, color="0.55",
                          ha="center")
    plt.tight_layout()
    save(fig, output_dir, "wd_chinchilla_optimal")


# ============================================================
# decomposition_data: fitted P per arm, beside the loss decomposition
# ============================================================

def plot_decomposition_data(arms, laws, p1_laws, dfs, show_lambda, output_dir,
                            model_name="250m", U_D_val=100e6, U_D_label="100M"):
    """1×3: P bar (narrow) + decomposition for each arm."""
    N = MODEL_PARAMS[model_name]
    epochs = np.linspace(1, 16, 300)

    curves = {}
    for arm in arms:
        law = laws[arm.key]
        base = law.base.predict(N, U_D_val * epochs)
        curves[arm.key] = (base, law.predict(N, U_D_val, epochs) - base)
    y_lo = min(b.min() for b, _ in curves.values()) - 0.02
    y_hi = max((b + p).max() for b, p in curves.values()) + 0.02
    for arm in arms:
        cell = dfs[arm.key]
        cell = cell[(cell["model"] == model_name) & (cell["budget"] == U_D_label)]
        if len(cell) > 0:
            y_lo = min(y_lo, cell["val_loss"].min() - 0.005)
            y_hi = max(y_hi, cell["val_loss"].max() + 0.005)

    fig = plt.figure(figsize=(TEXTWIDTH, TEXTWIDTH * 0.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.55, 2], wspace=0.25)
    ax_bar = fig.add_subplot(gs[0])
    gs_decomp = gs[1].subgridspec(1, 2, wspace=0.05)
    ax_a = fig.add_subplot(gs_decomp[0])
    ax_b = fig.add_subplot(gs_decomp[1], sharey=ax_a)

    # --- Left: the one-parameter form's coefficient P per arm ---
    P = [p1_laws[arm.key].params["P"] for arm in arms]
    x = np.arange(len(arms))
    bars = ax_bar.bar(x, P, color=[arm.color for arm in arms], edgecolor="white",
                      linewidth=0.6, width=0.5)
    ax_bar.text(bars[1].get_x() + bars[1].get_width() / 2, bars[1].get_height() + max(P) * 0.03,
                f"{100 * (P[1] - P[0]) / P[0]:+.0f}%", ha="center", va="bottom", fontsize=7,
                fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([arm.label.replace(" ", "\n", 1) for arm in arms], fontsize=6)
    ax_bar.set_ylabel(r"Overfitting coefficient $P$")

    # --- Middle and right: decomposition per arm, with the other arm as a ghost ---
    for ax, arm, other in ((ax_a, arms[0], arms[1]), (ax_b, arms[1], arms[0])):
        base, penalty = curves[arm.key]
        ax.plot(epochs, base, color="0.5", linewidth=1.0, linestyle=":",
                label=r"Chinchilla ($D_\mathrm{total}$)")
        ax.plot(epochs, base + penalty, color=arm.color, linewidth=1.4, label="Add. Penalty")
        ax.fill_between(epochs, base, base + penalty, color=arm.color, alpha=0.25,
                        label="Overfitting penalty")
        ob, op = curves[other.key]
        ax.plot(epochs, ob + op, color=other.color, linewidth=0.9, linestyle="--", zorder=2,
                alpha=0.7, label=other.label)
        cell = dfs[arm.key]
        cell = cell[(cell["model"] == model_name) & (cell["budget"] == U_D_label)].sort_values("epochs")
        if len(cell) > 0:
            ax.scatter(cell["epochs"].values, cell["val_loss"].values, color="black", s=24,
                       zorder=5, edgecolors="white", linewidths=0.4)
        ax.set_xlabel("Epochs")
        if ax is ax_a:
            ax.set_ylabel("CLM validation loss")
        ax.set_title(arm.title(show_lambda), fontsize=7, pad=4)
        ax.set_ylim(y_lo, y_hi)
        ax.legend(fontsize=6, handlelength=1.8, handletextpad=0.3, borderpad=0.3,
                  labelspacing=0.25)
    plt.setp(ax_b.get_yticklabels(), visible=False)

    bar_mid_x = (ax_bar.get_position().x0 + ax_bar.get_position().x1) / 2
    fig.text(bar_mid_x, 1.06, "Overfitting coefficient\n" r"$P \cdot R_D \cdot N \,/\, U_D$",
             ha="center", fontsize=9, va="top", linespacing=1.3)
    mid_x = (ax_a.get_position().x0 + ax_b.get_position().x1) / 2
    fig.text(mid_x, 1.06,
             rf"Loss decomposition ($N = \mathrm{{{model_name}}}$, $U_D = {U_D_label}$)",
             ha="center", fontsize=9, va="top")
    save(fig, output_dir, f"wd_decomposition_data_{model_name}_{U_D_label}")


# ============================================================
# allocation_comparison: allocation frontiers and the crossover compute
# ============================================================

def plot_allocation_comparison(arms, laws, show_lambda, output_dir, U_D=250e6, U_D_label="250M",
                               C_annotate=3e18, C_window=(1e18, 2e19)):
    """N vs D_total allocation frontier and compute-optimal loss for two arms.

    C_window is the compute range the right panel shows and the only range in
    which a crossover is reported; outside it the epoch bound pins the optimizer
    at one epoch and a sign change is an artifact of the grid.
    """
    a, b = arms

    # Allocation curves: Chinchilla closed form (ignores U_D) and the 4p law
    curves = {}
    for arm in arms:
        law = laws[arm.key]
        for law_name in ("chinchilla", "additive_4p"):
            Ns, Ds = [], []
            for C in np.logspace(15, 20, 1000):
                if law_name == "chinchilla":
                    N, D, _ = law.base.optimal(C)
                    ep = D / U_D
                else:
                    _, N, ep = allocate.optimal_allocation(law, C, U_D)
                if N is None or N < 1e5 or (law_name != "chinchilla" and ep < 1.01):
                    continue
                Ns.append(N)
                Ds.append(ep * U_D)
            curves[(arm.key, law_name)] = (np.array(Ns), np.array(Ds))

    C_fine = np.logspace(15, 21, 800)
    L_star = {arm.key: allocate.frontier(laws[arm.key], C_fine, U_D) for arm in arms}
    C_cross = allocate.crossover(laws["a"], laws["b"], U_D, C_fine, window=C_window)
    if C_cross is not None:
        print(f"  Crossover at C={C_cross:.2e}")
    else:
        print(f"  No crossover in C=[{C_window[0]:.0e}, {C_window[1]:.0e}]")

    fig, (ax_alloc, ax_loss) = plt.subplots(1, 2, figsize=(TEXTWIDTH, TEXTWIDTH * 0.25),
                                            gridspec_kw={"wspace": 0.35})

    # ---------------- LEFT: N vs D allocation frontier ----------------
    # Background: compute-optimal loss difference per iso-compute band
    delta_C = L_star["a"] - L_star["b"]
    valid = np.isfinite(delta_C)
    D_m, N_m = np.meshgrid(np.logspace(np.log10(U_D * 0.7), np.log10(U_D * 20), 300),
                           np.logspace(np.log10(1.5e7), np.log10(10e9), 300))
    delta_m = np.interp(np.log10(6 * N_m * D_m), np.log10(C_fine[valid]), delta_C[valid])
    vlim = np.percentile(np.abs(delta_m), 80)
    ax_alloc.pcolormesh(D_m, N_m, delta_m,
                        cmap=LinearSegmentedColormap.from_list("ab", [a.color, "#FFFFFF", b.color]),
                        norm=TwoSlopeNorm(vcenter=0, vmin=-vlim, vmax=vlim),
                        alpha=0.1, shading="gouraud", zorder=0, rasterized=True)

    for (key, law_name), (Ns, Ds) in curves.items():
        ax_alloc.plot(Ds, Ns, color=ALLOC_COLORS[(key, law_name)], zorder=3, **ALLOC_STYLES[law_name])

    for arm in arms:
        loss, N_pr, ep = allocate.optimal_allocation(laws[arm.key], C_annotate, U_D)
        if N_pr is not None:
            ax_alloc.scatter([ep * U_D], [N_pr], color=ALLOC_COLORS[(arm.key, "additive_4p")],
                             s=40, zorder=5, edgecolors="white", linewidths=0.6)
            print(f"  {arm.label} additive_4p @ C={C_annotate:.1e}: "
                  f"N={N_pr:.2e}, ep={ep:.2f}, loss={loss:.4f}")

    for ep_ref in [1, 2, 4, 8, 16]:
        ax_alloc.axvline(ep_ref * U_D, color="0.45", linewidth=0.7, linestyle=":", zorder=1)
        ax_alloc.text(ep_ref * U_D * 1.15, 0.02, f"{ep_ref}ep", fontsize=6, color="0.30",
                      va="bottom", ha="left", fontweight="medium",
                      transform=ax_alloc.get_xaxis_transform())
    if C_cross is not None:
        D_iso = np.logspace(np.log10(U_D * 0.7), np.log10(U_D * 20), 200)
        ax_alloc.plot(D_iso, C_cross / (6 * D_iso), color="0.3", linewidth=1.0,
                      linestyle="--", zorder=2)
    ax_alloc.set_xscale("log")
    ax_alloc.set_yscale("log")
    ax_alloc.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax_alloc.yaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax_alloc.set_xlabel("Total training tokens $D$")
    ax_alloc.set_ylabel("Parameters $N$")
    ax_alloc.set_title(rf"Compute-optimal allocation  ($U_D = {U_D_label}$)", fontsize=8, pad=6)
    ax_alloc.set_xlim(U_D * 0.7, U_D * 20)
    ax_alloc.set_ylim(1.5e7, 10e9)

    # ---------------- RIGHT: compute-optimal loss L*(C) ----------------
    for arm in arms:
        mask = np.isfinite(L_star[arm.key])
        ax_loss.plot(C_fine[mask], L_star[arm.key][mask], color=arm.color, zorder=3,
                     linestyle="-", linewidth=1.6)
    if C_cross is not None:
        both = np.isfinite(L_star["a"]) & np.isfinite(L_star["b"])
        L_cross = np.interp(np.log10(C_cross), np.log10(C_fine[both]), L_star["a"][both])
        ax_loss.axvline(C_cross, color="0.4", linewidth=0.7, linestyle="--", zorder=1)
        ax_loss.scatter([C_cross], [L_cross], color="0.3", s=25, zorder=5,
                        edgecolors="white", linewidths=0.4)
        C_exp = int(np.floor(np.log10(C_cross)))
        ax_loss.annotate(
            f"Crossover\n$C = {C_cross / 10 ** C_exp:.1f}\\times 10^{{{C_exp}}}$",
            xy=(C_cross, L_cross), xytext=(0.55, 0.50), textcoords="axes fraction",
            fontsize=6.5, color="0.2", ha="center", va="bottom", fontweight="bold",
            linespacing=1.4,
            arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.8, connectionstyle="arc3,rad=-0.2"))
    ax_loss.set_xscale("log")
    ax_loss.set_xlabel("Compute $C$ (FLOPs)")
    ax_loss.set_ylabel("Compute-optimal loss")
    ax_loss.set_title(rf"Compute-optimal loss  ($U_D = {U_D_label}$)", fontsize=8, pad=6)
    ax_loss.set_xlim(*C_window)
    # y-limits from the curves inside the window, so either arm stays visible
    in_window = (C_fine >= C_window[0]) & (C_fine <= C_window[1])
    shown = np.concatenate([L_star[k][np.isfinite(L_star[k]) & in_window] for k in L_star])
    pad = 0.05 * (shown.max() - shown.min())
    ax_loss.set_ylim(shown.min() - pad, shown.max() + pad)

    handles = [mlines.Line2D([], [], color=arm.color, linewidth=1.4, linestyle="-",
                             label=arm.title(show_lambda)) for arm in arms]
    handles += [mlines.Line2D([], [], color="0.4", linewidth=1.2, linestyle="--", label="Chinchilla"),
                mlines.Line2D([], [], color="0.4", linewidth=1.4, linestyle="-", label="Add. Penalty")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6, handlelength=2.0,
               handletextpad=0.4, columnspacing=1.5, borderpad=0.4, bbox_to_anchor=(0.5, -0.3))
    save(fig, output_dir, f"allocation_comparison_{U_D_label}")


def print_parameter_table(arms):
    """Side-by-side Phase 1 and four-parameter Phase 2 parameters."""
    a, b = arms
    p1 = {arm.key: load_chinchilla_params(chinchilla_path(arm.name)) for arm in arms}
    p2 = {arm.key: load_repetition_results(repetition_path(arm.name))["additive_4p"]
          for arm in arms}
    print("\n" + "=" * 72)
    print(f"  Chinchilla Law: {a.label} vs {b.label}")
    print("=" * 72)
    print(f"  {'Param':<8s} {a.label:>12s} {b.label:>12s} {'Diff%':>8s}")
    for key in ["E", "A", "alpha", "B", "beta"]:
        va, vb = p1["a"]["params"][key], p1["b"]["params"][key]
        print(f"  {key:<8s} {va:>12.6f} {vb:>12.6f} {100 * (vb - va) / abs(va):>+7.1f}%")
    for arm in arms:
        print(f"  {arm.label} R²: {p1[arm.key]['r_squared']:.6f}  (n={p1[arm.key]['n_data']})")
    print("\n  Additive penalty (4p):")
    print(f"  {'Param':<8s} {a.label:>12s} {b.label:>12s} {'Diff%':>8s}")
    for key in ["P", "delta", "kappa", "gamma"]:
        va, vb = p2["a"]["params"][key], p2["b"]["params"][key]
        print(f"  {key:<8s} {va:>12.6g} {vb:>12.6g} {100 * (vb - va) / abs(va):>+7.1f}%")
    for arm in arms:
        print(f"  {arm.label}: R²_multi={p2[arm.key]['r_squared_multi']:.4f}, "
              f"Huber={p2[arm.key]['huber_loss']:.6f}")
    print("=" * 72)


ALL_FIGURES = ["chinchilla_optimal", "decomposition_data", "allocation_comparison", "param_table"]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the scaling-law fits of two arms (default: standard vs λ=1.0)")
    parser.add_argument("--arm-a", default="standard", choices=sorted(ARMS))
    parser.add_argument("--arm-b", default="wd1.0", choices=sorted(ARMS))
    parser.add_argument("--label-a", default="Standard WD", help="Display label for arm A.")
    parser.add_argument("--label-b", default="Strong WD", help="Display label for arm B.")
    parser.add_argument("--output-dir", default="figures/wd_comparison")
    parser.add_argument("--figures", nargs="+", default=["all"], choices=ALL_FIGURES + ["all"])
    args = parser.parse_args(argv)
    figs = set(args.figures)
    gen_all = "all" in figs

    arms = _arms(args)
    # Annotate labels with lambda only when the comparison is about weight decay.
    show_lambda = arms[0].wd != arms[1].wd
    setup_style()
    laws = {arm.key: load_law(arm.name, "additive_4p") for arm in arms}
    p1_laws = {arm.key: load_law(arm.name, "additive_1p") for arm in arms}
    dfs = {arm.key: load_arm(arm.name) for arm in arms}
    for arm in arms:
        print(f"Loaded {arm.label} ({arm.name}): {len(dfs[arm.key])} runs")

    if gen_all or "param_table" in figs:
        print_parameter_table(arms)
    if gen_all or "chinchilla_optimal" in figs:
        print("\n--- Chinchilla compute-optimal ---")
        plot_chinchilla_optimal(arms, laws, show_lambda, args.output_dir)
    if gen_all or "decomposition_data" in figs:
        print("\n--- Decomposition with data + P bar ---")
        plot_decomposition_data(arms, laws, p1_laws, dfs, show_lambda, args.output_dir)
    if gen_all or "allocation_comparison" in figs:
        print("\n--- Allocation comparison ---")
        plot_allocation_comparison(arms, laws, show_lambda, args.output_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
