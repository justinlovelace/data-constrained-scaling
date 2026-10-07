#!/usr/bin/env python3
"""What should I train? Compute-optimal (model size, epochs) under a data limit.

For each unique-token budget U_D and compute budget C, every law picks the
whole number of epochs that minimizes its predicted loss, with the model size
then fixed by C = 6 N U_D epochs. This is how the paper chose its prescriptive
validation configs.

A * marks a recommendation outside what the arm's runs cover (a larger model,
or more epochs, than any run trained) -- an extrapolation of the law.

Usage:
    python -m scripts.prescribe --arm standard --unique-tokens 250M 500M --compute 5e18 1e19 2e19
    python -m scripts.prescribe --arm wd1.0 --laws additive_4p
"""

import argparse

from dcscaling import allocate
from dcscaling.laws import FORM_ORDER
from dcscaling.runs import ARMS, load_arm, load_law

DEFAULT_LAWS = ["chinchilla", "muennighoff_dn", "additive_4p"]


def parse_tokens(s):
    """'250M' -> 250e6, '1.5B' -> 1.5e9, '4e8' -> 4e8."""
    t = s.strip().upper()
    scale = {"M": 1e6, "B": 1e9}.get(t[-1:], 1.0)
    try:
        return float(t[:-1] if scale != 1.0 else t) * scale
    except ValueError:
        raise ValueError(f"Cannot parse token count {s!r}; use e.g. 250M, 1.5B or 4e8") from None


def prescribe(arm, unique_tokens, computes, laws=DEFAULT_LAWS):
    """One row per (U_D, C, law): the recommended N and epochs and predicted loss."""
    df = load_arm(arm)
    max_N, max_epochs = df["N"].max(), df["epochs"].max()
    fitted = {law: load_law(arm, law) for law in laws}
    rows = []
    for U_D in unique_tokens:
        for C in computes:
            for name, law in fitted.items():
                loss, N, ep = allocate.optimal_epochs(law, C, U_D)
                rows.append({"U_D": U_D, "C": C, "law": name, "loss": loss, "N": N, "epochs": ep,
                             "extrapolated": N is not None and (N > max_N or ep > max_epochs)})
    return rows


def _size(x):
    return f"{x / 1e9:.2f}B" if x >= 1e9 else f"{x / 1e6:.0f}M"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default="standard", choices=sorted(ARMS))
    p.add_argument("--unique-tokens", nargs="+", default=["250M", "500M"])
    p.add_argument("--compute", nargs="+", type=float, default=[5e18, 1e19, 2e19],
                   help="Training compute budgets in FLOPs.")
    p.add_argument("--laws", nargs="+", default=DEFAULT_LAWS, choices=["chinchilla", *FORM_ORDER])
    args = p.parse_args(argv)

    rows = prescribe(args.arm, [parse_tokens(u) for u in args.unique_tokens], args.compute, args.laws)
    w = 26
    print(f"arm: {args.arm}   (* = beyond the largest model or epoch count the arm's runs trained)")
    for U_D in sorted({r["U_D"] for r in rows}):
        print(f"\nU_D = {_size(U_D)}\n  {'C (FLOPs)':>10} |" + "".join(f" {law:>{w}} |" for law in args.laws))
        for C in args.compute:
            cells = []
            for law in args.laws:
                r = next(r for r in rows if r["U_D"] == U_D and r["C"] == C and r["law"] == law)
                cell = ("infeasible" if r["N"] is None else
                        f"{_size(r['N'])}{'*' if r['extrapolated'] else ''} x {r['epochs']} ep  "
                        f"L={r['loss']:.3f}")
                cells.append(f" {cell:>{w}} |")
            print(f"  {C:>10.1e} |" + "".join(cells))


if __name__ == "__main__":
    main()
