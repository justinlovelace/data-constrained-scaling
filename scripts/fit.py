#!/usr/bin/env python3
"""Fit the scaling laws to the released runs.

Phase 1 fits the Chinchilla law to an arm's single-epoch sweep; Phase 2 locks
it and fits every repetition form to all of the arm's runs. With --bootstrap,
also estimates each Phase 2 parameter's uncertainty (off by default: it
refits every form 250 times, ~20 min per arm on 12 cores).

Writes, per arm, under --fits-root (default: ./refits; the paper's fits in
dcscaling/data/fits are only overwritten with --fits-root dcscaling/data/fits):
    chinchilla_params.json      Phase 1 (with --phase2-only, a copy of the one used)
    repetition_results.json     Phase 2
    repetition_bootstrap.json   with --bootstrap

Usage:
    python -m scripts.fit --arm standard
    python -m scripts.fit --arm all
    python -m scripts.fit --arm wd1.0 --phase2-only --forms additive_4p
    python -m scripts.fit --arm standard --bootstrap
"""

import argparse
import filecmp
import json
import os
import shutil

from dcscaling import fit
from dcscaling.laws import FORM_ORDER, FORMS
from dcscaling.runs import (
    ARMS, FITS_ROOT, bootstrap_path, chinchilla_path, load_arm, load_chinchilla,
    phase1_rows, repetition_path,
)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=sorted(ARMS) + ["all"])
    p.add_argument("--fits-root", default="refits",
                   help="Where to write (default: ./refits). Pass dcscaling/data/fits to "
                        "overwrite the paper's fits.")
    p.add_argument("--phase2-only", action="store_true",
                   help="Keep Phase 1 as it is in --phase1-root and fit only Phase 2.")
    p.add_argument("--phase1-root", default=FITS_ROOT,
                   help="With --phase2-only: where to read Phase 1 "
                        "(default: dcscaling/data/fits).")
    p.add_argument("--forms", nargs="+", choices=FORM_ORDER, default=FORM_ORDER,
                   help="Phase 2 forms (default: all). A subset requires --phase2-only and "
                        "is merged into the existing repetition_results.json.")
    p.add_argument("--bootstrap", action="store_true",
                   help="Also bootstrap the Phase 2 parameters (slow; off by default).")
    p.add_argument("--n-bootstrap", type=int, default=250)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=None,
                   help="Processes for the bootstrap (default: all available CPUs).")
    return p


def _available_cpus():
    if hasattr(os, "sched_getaffinity"):  # Linux: respects the scheduler's allocation
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  wrote {path}")


def _merge(path, new, partial):
    """New entries in FORM_ORDER; with a partial refit, keep the other forms."""
    old = {}
    if partial and os.path.isfile(path):
        with open(path) as f:
            old = json.load(f)
    merged = {**old, **new}
    return {f: merged[f] for f in FORM_ORDER if f in merged}


def check_output(arm, args):
    """Refuse to leave the arm's output directory inconsistent."""
    boot = bootstrap_path(arm, args.fits_root)
    if not args.bootstrap and os.path.isfile(boot):
        with open(boot) as f:
            stale = [form for form in args.forms if form in json.load(f)]
        if stale:
            raise SystemExit(f"{boot} holds a bootstrap of {stale}, which this refit would leave "
                             f"out of date. Pass --bootstrap to refit it too, or choose another "
                             f"--fits-root.")
    target = chinchilla_path(arm, args.fits_root)
    if args.phase2_only and os.path.isfile(target):
        source = chinchilla_path(arm, args.phase1_root)
        if not filecmp.cmp(source, target, shallow=False):
            raise SystemExit(f"{target} holds a different Phase 1 than {source}; its Phase 2 "
                             f"fits would mix bases. Choose another --fits-root.")


def fit_arm(arm, args):
    df = load_arm(arm)
    print(f"\n=== {arm}: {len(df)} runs ({(df['epochs'] > 1).sum()} multi-epoch)")
    if args.phase2_only:
        base = load_chinchilla(arm, args.phase1_root)
        source, target = chinchilla_path(arm, args.phase1_root), chinchilla_path(arm, args.fits_root)
        print(f"  Phase 1 locked from {source}")
        if not os.path.isfile(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(source, target)
    else:
        p1 = fit.fit_chinchilla(phase1_rows(df))
        base = p1.base
        print(f"  Phase 1 (n={p1.n_data}): E={base.E:.4f} A={base.A:.2f} alpha={base.alpha:.4f} "
              f"B={base.B:.2f} beta={base.beta:.4f}  R2={p1.r_squared:.4f}")
        _write(chinchilla_path(arm, args.fits_root), p1.to_dict())

    results = {}
    for form in args.forms:
        r = fit.fit_repetition(form, df, base)
        results[form] = r.to_dict()
        params = ", ".join(f"{k}={v:.4g}" for k, v in r.law.params.items())
        print(f"  {FORMS[form].label:<28s} {params:<48s} R2={r.r_squared:.4f} "
              f"R2_multi={r.r_squared_multi:.4f} huber={r.huber_loss:.6f}")
    partial = list(args.forms) != FORM_ORDER
    _write(repetition_path(arm, args.fits_root),
           _merge(repetition_path(arm, args.fits_root), results, partial))

    if args.bootstrap:
        workers = args.workers or _available_cpus()
        print(f"  bootstrap: {args.n_bootstrap} resamples x {len(args.forms)} forms on "
              f"{workers} worker(s)")
        boot = fit.bootstrap(args.forms, df, base, n_bootstrap=args.n_bootstrap,
                             seed=args.bootstrap_seed, workers=workers)
        for form, e in boot.items():
            spread = ", ".join(f"{k} ±{v:.3g}" for k, v in e["mad"].items())
            print(f"    {form}: {spread}  ({e['n_success']}/{e['n_bootstrap']} resamples)")
        _write(bootstrap_path(arm, args.fits_root),
               _merge(bootstrap_path(arm, args.fits_root), boot, partial))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if list(args.forms) != FORM_ORDER and not args.phase2_only:
        raise SystemExit("--forms with a subset requires --phase2-only: refitting Phase 1 "
                         "invalidates every Phase 2 form fit on the old base.")
    arms = sorted(ARMS) if args.arm == "all" else [args.arm]
    for arm in arms:           # check every arm before fitting any
        check_output(arm, args)
    for arm in arms:
        fit_arm(arm, args)


if __name__ == "__main__":
    main()
