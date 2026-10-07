"""The run table, fitting, the bootstrap, and the two command-line tools."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from dcscaling import fit
from dcscaling.runs import (
    RUNS_CSV, load_arm, load_chinchilla, load_law, load_runs, phase1_rows, repetition_path,
)
from scripts import fit as fit_cli
from scripts import prescribe


@pytest.mark.parametrize("arm,n,n_multi,n_phase1", [
    ("standard", 153, 81, 60),
    ("fineweb_edu", 135, 82, 53),
    ("wd0.5", 138, 85, 53),
    ("wd1.0", 138, 85, 53),
    ("wd3.0", 138, 85, 53),
])
def test_arm_row_counts(arm, n, n_multi, n_phase1):
    """The row sets the paper's fits are computed on."""
    df = load_arm(arm)
    assert (len(df), (df["epochs"] > 1).sum(), len(phase1_rows(df))) == (n, n_multi, n_phase1)


def test_order_does_not_depend_on_file_order(tmp_path):
    """The fits sum a float32 loss over rows, so the loader fixes their order."""
    shuffled = tmp_path / "runs.csv"
    pd.read_csv(RUNS_CSV).sample(frac=1, random_state=0).to_csv(shuffled, index=False)
    pd.testing.assert_frame_equal(load_runs("standard"),
                                  load_runs("standard", path=str(shuffled)))


class _Raises(torch.nn.Module):
    def __init__(self, message):
        super().__init__()
        self.x, self.message = torch.nn.Parameter(torch.tensor(1.0)), message

    def forward(self, X):
        raise RuntimeError(self.message)


def test_multistart_skips_diverged_starts_but_not_bugs():
    X, y = torch.ones(4, 1), torch.ones(4)
    overflow = "value cannot be converted to type float without overflow"
    assert fit.multistart(_Raises, [(overflow,)], X, y) == (None, float("inf"))
    with pytest.raises(RuntimeError, match="a bug"):
        fit.multistart(_Raises, [("a bug",)], X, y)


def test_fit_repetition_from_user_columns():
    """Users bring (N, U_D, epochs, val_loss); R_D is derived."""
    df = load_arm("standard")[["N", "U_D", "epochs", "val_loss"]]
    r = fit.fit_repetition("additive_1p", df, load_chinchilla("standard"))
    assert r.law.params["P"] == pytest.approx(0.02305, rel=1e-3)
    assert (r.n_data, r.n_multi) == (153, 81)
    assert 0.98 < r.r_squared < 0.99 and 0.94 < r.r_squared_multi < 0.96


def test_bootstrap_is_stratified_and_seeded():
    df = load_arm("standard")
    N = df["N"].values
    counts = {n: (N == n).sum() for n in np.unique(N)}
    for idx in fit.stratified_resamples(N, 3, seed=0):
        assert {n: (N[idx] == n).sum() for n in counts} == counts

    def run(workers):
        return fit.bootstrap(["additive_1p"], df, load_chinchilla("standard"),
                             n_bootstrap=4, seed=0, workers=workers)["additive_1p"]

    entry = run(1)
    draws = np.array(entry["draws"]["P"])
    assert entry["n_success"] == 4
    assert entry["mad"]["P"] == pytest.approx(1.4826 * np.median(np.abs(draws - np.median(draws))))
    assert run(2)["draws"] == entry["draws"]      # same draws from a worker pool


def test_fit_cli_phase2_only(tmp_path):
    root = str(tmp_path)
    fit_cli.main(["--arm", "standard", "--phase2-only", "--forms", "additive_1p", "--fits-root", root])
    fit_cli.main(["--arm", "standard", "--phase2-only", "--forms", "muennighoff_d", "--fits-root", root])
    with open(repetition_path("standard", root)) as f:
        out = json.load(f)
    assert list(out) == ["muennighoff_d", "additive_1p"]          # merged, in paper order
    assert out["additive_1p"]["params"]["P"] == pytest.approx(0.02305, rel=1e-3)
    # the output directory is self-contained: its Phase 1 is the one Phase 2 used
    assert load_law("standard", "additive_1p", root=root).base == load_chinchilla("standard")


def test_prescribe_cli(capsys):
    prescribe.main(["--arm", "standard", "--unique-tokens", "500M", "--compute", "2e19"])
    out = capsys.readouterr().out
    assert "2.22B* x 3 ep" in out
