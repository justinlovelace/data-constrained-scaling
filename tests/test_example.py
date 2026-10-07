"""examples/scaling_law_fit is a standalone copy of the method; it must fit the
paper's runs and agree with the library."""

import importlib.util
import os

import pandas as pd
import pytest

from dcscaling.runs import load_arm, load_repetition_results, repetition_path
from tests.conftest import REPO_ROOT

EXAMPLE = os.path.join(REPO_ROOT, "examples", "scaling_law_fit")


def test_example_data_is_the_papers_fit_set():
    ex = pd.read_csv(os.path.join(EXAMPLE, "scaling_data.csv"))
    df = load_arm("standard")
    for col, ref in (("params", "N"), ("unique_tokens", "U_D"), ("epochs", "epochs"),
                     ("sweep_phase", "sweep_phase"), ("val_loss", "val_loss")):
        assert (ex[col].to_numpy() == df[ref].to_numpy()).all(), col


@pytest.mark.slow
def test_example_agrees_with_the_committed_fits():
    """The example refits Phase 1 itself, so it lands within the tolerance the
    README states for a refit."""
    spec = importlib.util.spec_from_file_location(
        "fit_scaling_laws", os.path.join(EXAMPLE, "fit_scaling_laws.py"))
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    cp, results = example.run(os.path.join(EXAMPLE, "scaling_data.csv"))
    assert cp["E"] == pytest.approx(1.8383, abs=2e-3)
    committed = load_repetition_results(repetition_path("standard"))
    for form in ("additive_1p", "additive_2p", "additive_4p"):
        for k, v in committed[form]["params"].items():
            assert results[form]["params"][k] == pytest.approx(v, rel=1e-2), (form, k)
    for form in committed:
        assert results[form]["r2_multi"] == pytest.approx(committed[form]["r_squared_multi"],
                                                          abs=2e-3), form
