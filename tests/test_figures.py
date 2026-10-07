"""The paper figures regenerate (slow smoke test; figures are not a supported API)."""

import os

import pytest

from scripts.figures import compare_arms, method_figures, wd_sweep_frontiers


def _made(d, *names):
    for name in names:
        assert os.path.getsize(os.path.join(d, f"{name}.pdf")) > 0, name


@pytest.mark.slow
def test_method_figures(tmp_path):
    method_figures.main(["--output-dir", str(tmp_path)])
    _made(tmp_path, "residual_power", "our_law_fit", "empirical_vs_model_allocation_100M",
          "muennighoff_residuals")


@pytest.mark.slow
def test_compare_arms(tmp_path, capsys):
    compare_arms.main(["--output-dir", str(tmp_path)])
    _made(tmp_path, "wd_chinchilla_optimal", "wd_decomposition_data_250m_100M",
          "allocation_comparison_250M")
    assert "Crossover at C=3.23e+18" in capsys.readouterr().out


@pytest.mark.slow
def test_wd_sweep_frontiers(tmp_path, capsys):
    wd_sweep_frontiers.main(["--budgets", "100M", "200M", "400M", "--output-dir", str(tmp_path)])
    _made(tmp_path, "frontiers_4lambda")
    out = capsys.readouterr().out
    assert "3.48e+17" in out and "1.40e+19" in out
