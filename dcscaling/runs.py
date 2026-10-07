"""The released run table and fitted laws.

Every script reads its runs through ``load_runs`` / ``load_arm`` and its fits
through ``load_chinchilla`` / ``load_law`` (or the raw-JSON loaders below).

An *arm* is one fitted slice of the table: a study at a single weight decay. The
standard study and the FineWeb-Edu replication are single-λ studies; the weight
decay sweep contributes one arm per λ. ``wd0.1`` is the standard study's rows
refit as part of the sweep (see README).

The table and fits ship inside the package (``dcscaling/data``), so this works
from any directory and from any install.
"""

import json
import os

import pandas as pd

from dcscaling.constants import DATA_BUDGET_TOKENS
from dcscaling.laws import FORMS, Chinchilla, RepetitionLaw

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RUNS_CSV = os.path.join(DATA_DIR, "runs.csv")
FITS_ROOT = os.path.join(DATA_DIR, "fits")

COLUMNS = [
    "study", "dataset", "sweep_phase", "model", "params_total", "params_nonembed",
    "unique_tokens", "epochs", "weight_decay", "val_loss", "train_loss",
]

STUDY_WEIGHT_DECAYS = {
    "standard": (0.1,),
    "wd_sweep": (0.5, 1.0, 3.0),
    "fineweb_edu": (0.1,),
}


def wd_tag(wd: float) -> str:
    """Directory / arm tag for a weight decay: 0.1 -> 'wd0.1', 1.0 -> 'wd1.0'."""
    return f"wd{float(wd):.1f}"


# arm -> (study, weight decay, fits directory relative to the fits root)
ARMS = {
    "standard": {"study": "standard", "weight_decay": 0.1, "fits": "standard"},
    "fineweb_edu": {"study": "fineweb_edu", "weight_decay": 0.1, "fits": "fineweb_edu"},
}
for _wd in (0.1, 0.5, 1.0, 3.0):
    ARMS[wd_tag(_wd)] = {
        "study": "standard" if _wd == 0.1 else "wd_sweep",
        "weight_decay": _wd,
        "fits": os.path.join("wd_sweep", wd_tag(_wd)),
    }

_TOKENS_TO_LABEL = {float(v): k for k, v in DATA_BUDGET_TOKENS.items()}


def budget_label(tokens: float) -> str:
    """Inverse of DATA_BUDGET_TOKENS: 50e6 -> '50M', 3e9 -> '3B'."""
    try:
        return _TOKENS_TO_LABEL[float(tokens)]
    except KeyError:
        raise KeyError(
            f"{tokens!r} is not one of the study's unique-token budgets "
            f"({sorted(_TOKENS_TO_LABEL)})"
        ) from None


def load_runs(study: str, weight_decay: float | None = None,
              path: str = RUNS_CSV) -> pd.DataFrame:
    """Load one study (at one weight decay) from the released run table.

    Returns a frame with the fit variables named as in the paper --
    ``N`` (total params), ``U_D`` (unique tokens), ``R_D`` (epochs - 1),
    ``val_loss`` -- alongside ``model``, ``budget`` (the U_D label, e.g.
    '100M'), ``epochs``, ``sweep_phase`` and ``weight_decay``.

    Rows are returned in a fixed order: the fits sum a float32 Huber loss over
    rows, so their optimum moves in the third significant figure of A and B if
    the order changes. ``val_loss`` is the final sort key so that the few cells
    that were run more than once order deterministically. No rows are dropped
    or deduplicated.

    Raises:
        FileNotFoundError: the table is missing.
        ValueError: unknown study, empty selection, or a multi-λ study loaded
            without ``weight_decay``.
    """
    if study not in STUDY_WEIGHT_DECAYS:
        raise ValueError(
            f"Unknown study {study!r}; expected one of {sorted(STUDY_WEIGHT_DECAYS)}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found.")

    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")

    df = df[df["study"] == study]
    if weight_decay is None:
        wds = sorted(df["weight_decay"].unique())
        if len(wds) > 1:
            raise ValueError(
                f"Study {study!r} spans weight decays {wds}; pass weight_decay= "
                f"to select one. Arms are fit independently.")
    else:
        df = df[df["weight_decay"] == float(weight_decay)]
    if df.empty:
        raise ValueError(
            f"No runs for study={study!r} weight_decay={weight_decay!r}")

    out = df.copy()
    out["N"] = out["params_total"].astype(float)
    out["U_D"] = out["unique_tokens"].astype(float)
    out["R_D"] = out["epochs"] - 1
    out["budget"] = out["U_D"].map(budget_label)
    out = out.sort_values(
        ["sweep_phase", "N", "U_D", "epochs", "val_loss"], kind="mergesort")
    cols = ["study", "dataset", "sweep_phase", "model", "N", "params_nonembed",
            "U_D", "budget", "epochs", "R_D", "weight_decay", "val_loss",
            "train_loss"]
    return out[cols].reset_index(drop=True)


def load_arm(arm: str, path: str = RUNS_CSV) -> pd.DataFrame:
    """``load_runs`` for a named arm (see ``ARMS``)."""
    spec = _arm(arm)
    return load_runs(spec["study"], spec["weight_decay"], path=path)


def phase1_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The rows the Chinchilla law is fit on: single-epoch runs launched in the
    single-epoch sweep. Single-epoch runs launched with the multi-epoch sweep
    have ``sweep_phase == 2`` and are excluded."""
    return df[(df["sweep_phase"] == 1) & (df["epochs"] == 1)].reset_index(drop=True)


def _arm(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    return ARMS[arm]


def fits_dir(arm: str, root: str = FITS_ROOT) -> str:
    return os.path.join(root, _arm(arm)["fits"])


def chinchilla_path(arm: str, root: str = FITS_ROOT) -> str:
    return os.path.join(fits_dir(arm, root), "chinchilla_params.json")


def repetition_path(arm: str, root: str = FITS_ROOT) -> str:
    return os.path.join(fits_dir(arm, root), "repetition_results.json")


def bootstrap_path(arm: str, root: str = FITS_ROOT) -> str:
    return os.path.join(fits_dir(arm, root), "repetition_bootstrap.json")


CHINCHILLA_KEYS = ("E", "A", "alpha", "B", "beta")


def _load_json(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found. Produce it with: python -m scripts.fit")
    with open(path) as f:
        return json.load(f)


def load_chinchilla_params(path: str) -> dict:
    """Raw Phase 1 fit: ``{"params": {E, A, alpha, B, beta}, "r_squared", ...}``."""
    raw = _load_json(path)
    missing = [k for k in CHINCHILLA_KEYS if k not in raw.get("params", {})]
    if missing:
        raise KeyError(f"{path} lacks Chinchilla params {missing}")
    return raw


def load_repetition_results(path: str) -> dict:
    """Raw Phase 2 fit: ``{form: {"params": {...}, "r_squared", ...}}``."""
    raw = _load_json(path)
    for form, entry in raw.items():
        if form not in FORMS:
            raise KeyError(f"{path}: unknown form {form!r}")
        if "params" not in entry:
            raise KeyError(f"{path}: form {form!r} has no 'params'")
    return raw


def load_chinchilla(arm: str, root: str = FITS_ROOT) -> Chinchilla:
    """The committed Phase 1 law of an arm."""
    p = load_chinchilla_params(chinchilla_path(arm, root))["params"]
    return Chinchilla(**{k: p[k] for k in CHINCHILLA_KEYS})


def load_law(arm: str, form: str, root: str = FITS_ROOT) -> RepetitionLaw:
    """The committed law of an arm: ``form`` on the arm's Phase 1 base.

    ``form`` is ``"chinchilla"`` (every token counted as fresh) or one of
    ``dcscaling.laws.FORM_ORDER``.
    """
    base = load_chinchilla(arm, root)
    if form == "chinchilla":
        return RepetitionLaw("chinchilla", base, {})
    fits = load_repetition_results(repetition_path(arm, root))
    if form not in fits:
        raise KeyError(f"{repetition_path(arm, root)} has no fit of {form!r}")
    return RepetitionLaw(form, base, fits[form]["params"])
