#!/usr/bin/env python3
"""The method figures for the additive-penalty law.

  residual_power        — residual vs R_D per model size, with a shared-exponent
                          power-law fit, showing the penalty is superlinear in R_D.
  our_law               — per-cell panels: observed loss plus the Chinchilla,
                          Muennighoff D-hat/N-hat and additive-penalty predictions.
  empirical_allocation  — observed loss over the (N, epochs) grid at one U_D, beside
                          the compute-optimal allocation each law recommends.
  muennighoff_residuals — per-cell Muennighoff curves, showing both effective-data
                          forms underpredict at high repetition.

Usage:
    python -m scripts.figures.method_figures
    python -m scripts.figures.method_figures --figures our_law empirical_allocation
"""

import argparse

import matplotlib.lines as mlines
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from scipy.interpolate import RBFInterpolator

from dcscaling import allocate
from dcscaling.constants import DATA_BUDGET_TOKENS, MODEL_PARAMS
from dcscaling.runs import ARMS, load_arm, load_law
from scripts.figures._style import COLWIDTH, TEXTWIDTH, fmt_tokens, plt, save, setup_style

# Model sizes with full epoch sweeps at U_D = 100M (the empirical panel)
MODEL_ORDER = ["25m", "50m", "125m", "250m", "500m"]

# (model, budget) cells shown in the per-cell panels
PANEL_CELLS = [("50m", "200M"), ("125m", "200M"), ("250m", "200M"), ("500m", "200M")]

LAW_STYLES = {
    "chinchilla": {"color": "#4477AA", "linestyle": "-", "linewidth": 1.2,
                   "label": r"Chinchilla ($D_\mathrm{total}$)"},
    "muennighoff_dn": {"color": "#228833", "linestyle": "-.", "linewidth": 1.2,
                       "label": r"Exp. Decay $\widehat{D},\,\widehat{N}$"},
    "additive_4p": {"color": "#AA3377", "linestyle": "-", "linewidth": 1.2,
                    "label": "Add. Penalty"},
}

ALLOC_COLORS = {"chinchilla": "#888888", "muennighoff_dn": "#CC3355", "additive_4p": "#4477AA"}
ALLOC_LABELS = {"chinchilla": "Chinchilla",
                "muennighoff_dn": r"Exp. Decay $\widehat{D},\,\widehat{N}$",
                "additive_4p": "Add. Penalty (4p)"}
ALLOC_STYLES = {"chinchilla": {"linestyle": "--", "linewidth": 1.6},
                "muennighoff_dn": {"linestyle": "-.", "linewidth": 1.6},
                "additive_4p": {"linestyle": "-", "linewidth": 1.8}}


def _cell_title(model, budget):
    return rf"$N = \mathrm{{{model}}}$, $U_D = \mathrm{{{budget}}}$"


def _fmt_params(x, _):
    return f"{x / 1e9:.1f}B" if x >= 1e9 else f"{x / 1e6:.0f}M"


# ============================================================
# residual_power: the repetition residual grows as R_D^delta
# ============================================================

def plot_residual_power(df, base, output_dir):
    """1x3 panel: residual vs R_D with power-law fit C_i * R_D^delta.

    delta is tied across all (model, budget) cells; C_i is independent per cell.
    Shows superlinear overfitting (delta > 1) with a shared exponent.
    """
    panel_models = ["125m", "250m", "500m"]
    budgets = ["100M", "200M", "400M"]
    budget_colors = {"100M": "#4477AA", "200M": "#EE6677", "400M": "#228833"}

    cells = []
    for model in panel_models:
        for budget in budgets:
            cell = df[(df["model"] == model) & (df["budget"] == budget)]
            if cell.empty:
                continue
            cell = cell.sort_values("epochs")
            R_D = cell["R_D"].values
            predicted = base.predict(cell["N"].values, cell["U_D"].values * (1.0 + R_D))
            residual = cell["val_loss"].values - predicted
            multi = R_D > 0
            if multi.sum() < 2:
                continue
            cells.append({"model": model, "budget": budget,
                          "R_D": R_D, "residual": residual, "multi": multi})
    if not cells:
        raise SystemExit("residual_power: no cells with at least two multi-epoch runs")

    # Grid-search delta: for each delta, solve C_i in closed form, compute total SSE
    best_delta, best_sse = 1.0, float("inf")
    for delta in np.linspace(0.5, 3.0, 500):
        sse = 0.0
        for c in cells:
            rd_pow = c["R_D"][c["multi"]] ** delta
            res_m = c["residual"][c["multi"]]
            C_i = np.sum(res_m * rd_pow) / np.sum(rd_pow ** 2)
            sse += np.sum((res_m - C_i * rd_pow) ** 2)
        if sse < best_sse:
            best_sse, best_delta = sse, delta

    # Overall R² (through-origin)
    ss_res_total, ss_tot_total = 0.0, 0.0
    for c in cells:
        rd_pow = c["R_D"][c["multi"]] ** best_delta
        res_m = c["residual"][c["multi"]]
        c["C_i"] = np.sum(res_m * rd_pow) / np.sum(rd_pow ** 2)
        ss_res_total += np.sum((res_m - c["C_i"] * rd_pow) ** 2)
        ss_tot_total += np.sum(res_m ** 2)
    r2_global = 1.0 - ss_res_total / ss_tot_total

    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, COLWIDTH * 0.3), sharey=True)
    cell_idx = {(c["model"], c["budget"]): c for c in cells}
    for ax, model in zip(axes, panel_models):
        for budget in budgets:
            c = cell_idx.get((model, budget))
            if c is None:
                continue
            color = budget_colors[budget]
            ax.scatter(c["R_D"], c["residual"], color=color, marker="o",
                       s=24, zorder=3, edgecolors="white", linewidths=0.4)
            R_line = np.linspace(0.1, c["R_D"].max() * 1.05, 50)
            ax.plot(R_line, c["C_i"] * R_line ** best_delta,
                    color=color, linewidth=0.9, linestyle="--", alpha=0.7, zorder=2)
        ax.axhline(0, color="0.7", linewidth=0.5, zorder=1)
        ax.set_title(rf"$N = \mathrm{{{model}}}$", fontsize=8, pad=4)
        if ax is axes[0]:
            ax.set_ylabel("Loss penalty")

    axes[0].text(0.05, 0.95, rf"shared $\delta = {best_delta:.2f}$" "\n" rf"$R^2 = {r2_global:.3f}$",
                 ha="left", va="top", fontsize=6.5, color="0.3",
                 transform=axes[0].transAxes, linespacing=1.4)
    budget_handles = [
        mlines.Line2D([], [], color=budget_colors[b], marker="o", linestyle="--",
                      markersize=4, linewidth=0.9, label=rf"$U_D = \mathrm{{{b}}}$")
        for b in budgets
    ]
    fig.legend(handles=budget_handles, loc="lower center", ncol=len(budgets),
               fontsize=7, handletextpad=0.4, columnspacing=1.5,
               bbox_to_anchor=(0.5, -0.52))
    fig.subplots_adjust(wspace=0.15)
    fig.text(0.5, -0.24, r"Data repetitions $R_D$", ha="center", fontsize=8)
    save(fig, output_dir, "residual_power")


# ============================================================
# our_law / muennighoff_residuals: per-cell curves of several laws
# ============================================================

def _plot_cells(df, laws, keys, output_dir, name):
    """1x4 panel: observed loss per cell with each law's prediction vs R_D."""
    fig, axes = plt.subplots(1, len(PANEL_CELLS), figsize=(TEXTWIDTH, COLWIDTH * 0.4),
                             sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (model, budget) in zip(axes, PANEL_CELLS):
        N, U_D = MODEL_PARAMS[model], DATA_BUDGET_TOKENS[budget]
        cell = df[(df["model"] == model) & (df["budget"] == budget)].sort_values("epochs")
        R_D_obs, loss_obs = cell["R_D"].values, cell["val_loss"].values
        R_D_max = max(R_D_obs.max(), 15) if len(R_D_obs) > 0 else 15
        R_D_smooth = np.linspace(0, R_D_max, 200)
        for key in keys:
            ax.plot(R_D_smooth, laws[key].predict(N, U_D, R_D_smooth + 1), zorder=2,
                    **LAW_STYLES[key])
        ax.scatter(R_D_obs, loss_obs, color="black", s=24, zorder=4,
                   edgecolors="white", linewidths=0.4, label="Observed")
        if ax is axes[0]:
            ax.set_ylabel("Validation loss")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_title(_cell_title(model, budget), fontsize=7.5, pad=4)
        ax.set_xlim(-0.5, R_D_max + 0.5)

    fig.text(0.5, -0.08, r"Data repetitions $R_D$", ha="center", fontsize=8)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.35),
               handlelength=1.8, handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.35, bottom=0.18)
    save(fig, output_dir, name)


# ============================================================
# empirical_allocation: observed loss grid beside the allocation each law picks
# ============================================================

def plot_empirical_allocation(df, laws, output_dir, U_D=100e6, U_D_label="100M",
                              U_D_model=None, U_D_model_label=None, C_annotate=5e18):
    """1x2 panel: (left) empirical loss landscape, (right) model allocation frontier.

    Left panel shows actual runs at a fixed U_D as scatter points on N vs D_total
    axes, colored by observed loss, with RBF-interpolated contours. Right panel is
    each law's compute-optimal allocation at U_D_model.
    """
    U_D_model = U_D if U_D_model is None else U_D_model
    U_D_model_label = U_D_label if U_D_model_label is None else U_D_model_label

    # --- Empirical data at this U_D: the 5 model sizes with full epoch sweeps ---
    emp = df[(np.abs(df["U_D"] - U_D) < U_D * 0.05) &
             (df["model"].isin(set(MODEL_ORDER))) &
             (df["epochs"].isin([1, 2, 4, 8, 16]))].copy()
    emp["D_total"] = emp["epochs"] * U_D
    print(f"  Empirical data at U_D={U_D_label}: {len(emp)} runs, "
          f"models={sorted(emp['model'].unique())}, epochs={sorted(emp['epochs'].unique())}")
    # Replicates of a (model, epochs) cell are averaged
    emp_avg = emp.groupby(["model", "epochs"]).agg(
        N=("N", "first"), D_total=("D_total", "first"), val_loss=("val_loss", "mean"),
    ).reset_index()

    fig, (ax_emp, ax_model) = plt.subplots(1, 2, figsize=(TEXTWIDTH, TEXTWIDTH * 0.38),
                                           gridspec_kw={"wspace": 0.35})

    # ---------------- LEFT: empirical loss landscape ----------------
    losses = emp_avg["val_loss"].values
    rbf = RBFInterpolator(np.column_stack([np.log10(emp_avg["D_total"].values),
                                           np.log10(emp_avg["N"].values)]),
                          losses, kernel="thin_plate_spline", smoothing=0.01)
    xlim, ylim = (U_D * 0.7, U_D * 20), (1.5e7, 1.5e9)
    D_grid = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 200)
    N_grid = np.logspace(np.log10(ylim[0]), np.log10(ylim[1]), 200)
    D_mesh, N_mesh = np.meshgrid(D_grid, N_grid)
    L_interp = rbf(np.column_stack([np.log10(D_mesh).ravel(),
                                    np.log10(N_mesh).ravel()])).reshape(D_mesh.shape)

    loss_min, loss_max = losses.min(), losses.max()
    contour_levels = np.arange(np.floor(loss_min * 5) / 5, np.ceil(loss_max * 5) / 5 + 0.1, 0.2)
    contour_levels = contour_levels[(contour_levels >= loss_min - 0.2) &
                                    (contour_levels <= loss_max + 0.2)]
    # Truncate magma_r to drop the lightest end
    loss_cmap = LinearSegmentedColormap.from_list(
        "magma_r_clipped", plt.get_cmap("magma_r")(np.linspace(0.15, 0.95, 256)))

    vmin_emp, vmax_emp = loss_min - 0.05, loss_max + 0.05
    ax_emp.contour(D_mesh, N_mesh, L_interp, levels=contour_levels, cmap=loss_cmap,
                   vmin=vmin_emp, vmax=vmax_emp, linewidths=0.8, zorder=2)
    sc = ax_emp.scatter(emp_avg["D_total"], emp_avg["N"], c=emp_avg["val_loss"],
                        cmap=loss_cmap, vmin=vmin_emp, vmax=vmax_emp,
                        s=30, zorder=4, edgecolors="white", linewidths=0.5)
    cbar = fig.colorbar(sc, ax=ax_emp, shrink=0.85, pad=0.04, aspect=25)
    cbar.ax.set_title("Val loss", fontsize=7, pad=4)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
    cbar.ax.tick_params(labelsize=6)

    for ep_ref in [1, 2, 4, 8, 16]:
        D_ref = ep_ref * U_D
        if D_grid[0] <= D_ref <= D_grid[-1]:
            ax_emp.axvline(D_ref, color="0.45", linewidth=0.7, linestyle=":", zorder=1)
            ax_emp.text(D_ref * 1.08, 0.02, f"{ep_ref}ep", fontsize=6, color="0.30",
                        va="bottom", ha="left", fontweight="medium",
                        transform=ax_emp.get_xaxis_transform())
    ax_emp.set_xscale("log")
    ax_emp.set_yscale("log")
    ax_emp.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax_emp.yaxis.set_major_formatter(FuncFormatter(_fmt_params))
    ax_emp.set_xlabel("Total training tokens $D$")
    ax_emp.set_ylabel("Parameters $N$")
    ax_emp.set_title(rf"Observed CLM loss" "\n" rf"($U_D = {U_D_label}$)", fontsize=8, pad=6)

    # ---------------- RIGHT: allocation frontier at U_D_model ----------------
    UD_r = U_D_model
    base = laws["chinchilla"].base

    def solve(law_name, C):
        """(loss, N, epochs) the law recommends at compute C."""
        if law_name == "chinchilla":  # unconstrained: may use fewer tokens than U_D
            N, D, loss = base.optimal(C)
            return loss, N, D / UD_r
        # The D-hat/N-hat allocation is only searched above the Chinchilla-optimal
        # size for U_D, where its N-hat correction is active.
        min_N = base.optimal_model_size(UD_r) if law_name == "muennighoff_dn" else 1e6
        return allocate.optimal_allocation(laws[law_name], C, UD_r, min_N=min_N)

    law_names = ["chinchilla", "muennighoff_dn", "additive_4p"]
    results = {}
    for law_name in law_names:
        Ns, Ds = [], []
        for C in np.logspace(15, 20, 1000):
            loss, N, ep = solve(law_name, C)
            if N is None or N < 1e5 or (law_name != "chinchilla" and ep < 1.01):
                continue
            Ns.append(N)
            Ds.append(ep * UD_r)
        if Ns:
            results[law_name] = (np.array(Ns), np.array(Ds))

    # Model contours of the additive law
    D_m, N_m = np.meshgrid(np.logspace(np.log10(UD_r * 0.7), np.log10(UD_r * 20), 300),
                           np.logspace(np.log10(1e7), np.log10(10e9), 300))
    L_m = laws["additive_4p"].predict(N_m, UD_r, D_m / UD_r)
    model_levels = np.arange(1.0, 5.0, 0.2)
    in_axes = (D_m >= UD_r * 0.7) & (D_m <= UD_r * 20) & (N_m >= 1.5e7) & (N_m <= 10e9)
    vis_min, vis_max = float(np.nanmin(L_m[in_axes])), float(np.nanmax(L_m[in_axes]))
    drawn = model_levels[(model_levels >= vis_min) & (model_levels <= vis_max)]
    vmin_mod, vmax_mod = ((float(drawn.min()), float(drawn.max())) if drawn.size >= 2
                          else (vis_min, vis_max))
    ax_model.contour(D_m, N_m, L_m, levels=model_levels, cmap=loss_cmap,
                     vmin=vmin_mod, vmax=vmax_mod, linewidths=0.8, zorder=1)
    sm = ScalarMappable(norm=Normalize(vmin=vmin_mod, vmax=vmax_mod), cmap=loss_cmap)
    sm.set_array([])
    cbar2 = fig.colorbar(sm, ax=ax_model, shrink=0.85, pad=0.04, aspect=25)
    cbar2.ax.set_title("Pred. loss", fontsize=7, pad=4)
    cbar2.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
    cbar2.ax.tick_params(labelsize=6)

    for law_name, (Ns, Ds) in results.items():
        ax_model.plot(Ds, Ns, color=ALLOC_COLORS[law_name], label=ALLOC_LABELS[law_name],
                      zorder=3, **ALLOC_STYLES[law_name])

    for ep_ref in [1, 2, 4, 8, 16]:
        D_ref = ep_ref * UD_r
        ax_model.axvline(D_ref, color="0.45", linewidth=0.7, linestyle=":", zorder=1)
        ax_model.text(D_ref * 1.15, 0.02, f"{ep_ref}ep", fontsize=6, color="0.30",
                      va="bottom", ha="left", fontweight="medium",
                      transform=ax_model.get_xaxis_transform())

    ax_model.set_xscale("log")
    ax_model.set_yscale("log")
    ax_model.xaxis.set_major_formatter(FuncFormatter(fmt_tokens))
    ax_model.yaxis.set_major_formatter(FuncFormatter(_fmt_params))
    ax_model.set_xlabel("Total training tokens $D$")
    ax_model.set_ylabel("Parameters $N$")
    C_exp = int(np.log10(C_annotate))
    C_man = C_annotate / 10 ** C_exp
    ax_model.set_title(
        f"Compute Optimal Config\n($C = {C_man:.0f}\\times 10^{{{C_exp}}}, U_D = {U_D_model_label}$)",
        fontsize=8, pad=6)
    # Iso-compute line: C = 6·N·D  =>  N = C/(6·D)
    D_iso = np.logspace(np.log10(UD_r * 0.7), np.log10(UD_r * 20), 200)
    ax_model.plot(D_iso, C_annotate / (6 * D_iso), color="0.4", linewidth=1.0, linestyle="--",
                  zorder=2, label=f"$C = {C_man:.0f}\\times 10^{{{C_exp}}}$")
    ax_model.legend(loc="lower right", fontsize=6, handlelength=2.0, handletextpad=0.4,
                    labelspacing=0.35, borderpad=0.4, frameon=True, facecolor="white",
                    edgecolor="0.8", framealpha=1.0, bbox_to_anchor=(1.0, 0.06))

    for law_name in law_names:
        loss, N_opt, ep_opt = solve(law_name, C_annotate)
        if N_opt is not None and np.isfinite(loss):
            ax_model.scatter([ep_opt * UD_r], [N_opt], color=ALLOC_COLORS[law_name],
                             s=40, zorder=5, edgecolors="white", linewidths=0.6)
            print(f"  {law_name} @ C={C_annotate:.1e}: N={N_opt:.2e}, "
                  f"ep={ep_opt:.2f}, loss={loss:.4f}")

    ax_emp.set_xlim(U_D * 0.7, U_D * 20)
    ax_emp.set_ylim(1.5e7, 1.5e9)
    ax_model.set_xlim(UD_r * 0.7, UD_r * 20)
    ax_model.set_ylim(1.5e7, 10e9)
    save(fig, output_dir, f"empirical_vs_model_allocation_{U_D_label}")


# ============================================================
# Main
# ============================================================

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the method figures for the additive-penalty law")
    parser.add_argument("--arm", default="standard", choices=sorted(ARMS),
                        help="Which arm's runs and fits to plot (default: standard).")
    parser.add_argument("--output-dir", default="figures/method_figures")
    parser.add_argument("--figures", nargs="+", default=["all"],
                        choices=["residual_power", "our_law", "empirical_allocation",
                                 "muennighoff_residuals", "all"],
                        help="Which figures to generate (default: all)")
    args = parser.parse_args(argv)
    figs = set(args.figures)
    gen_all = "all" in figs

    setup_style()
    laws = {k: load_law(args.arm, k) for k in ("chinchilla", "muennighoff_dn", "additive_4p")}
    df = load_arm(args.arm)
    print(f"Arm {args.arm}: {len(df)} runs")

    if gen_all or "residual_power" in figs:
        print("\n--- Residual power-law (shared delta) ---")
        plot_residual_power(df, laws["chinchilla"].base, args.output_dir)
    if gen_all or "our_law" in figs:
        print("\n--- Our law fit ---")
        _plot_cells(df, laws, ["chinchilla", "muennighoff_dn", "additive_4p"],
                    args.output_dir, "our_law_fit")
    if gen_all or "empirical_allocation" in figs:
        print("\n--- Empirical vs model allocation ---")
        plot_empirical_allocation(df, laws, args.output_dir, U_D=100e6, U_D_label="100M",
                                  U_D_model=500e6, U_D_model_label="500M", C_annotate=2e19)
    if gen_all or "muennighoff_residuals" in figs:
        print("\n--- Muennighoff residuals ---")
        _plot_cells(df, laws, ["chinchilla", "muennighoff_dn"], args.output_dir,
                    "muennighoff_residuals")
    print("\nDone!")


if __name__ == "__main__":
    main()
