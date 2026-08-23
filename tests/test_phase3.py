"""
test_phase3.py

Tests for src/metrics.py and studies/validation.py.

IMPORTANT: the CSV data used in these tests is SYNTHETIC (invented
purely to exercise the code) and is generated inline as a Python
string, never read from data/validation/. It must never be mistaken
for real Knight & Hefner experimental data -- these tests check that
the validation SCRIPT works correctly, not that the BEMT tool has been
validated against real experiments (that requires the real dataset,
which is not yet available -- see data/validation/README.md).

Run with:  pytest tests/test_phase3.py -v
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.metrics import rmse, mae, mape
from studies.validation import (
    load_config, load_experimental_data, run_bemt_at_experimental_points,
    compute_error_metrics, make_plots, REQUIRED_COLUMNS,
)

# SYNTHETIC data only -- see module docstring. Values are not measured;
# they are simply plausible-looking numbers to exercise the pipeline.
_SYNTHETIC_CSV_WITH_FM = """collective_deg,CT_exp,CQ_exp,CP_exp,FM_exp
4,0.0015,,0.00015,0.35
8,0.0030,,0.00032,0.45
12,0.0046,,0.00060,0.42
"""

_SYNTHETIC_CSV_NO_FM = """collective_deg,CT_exp,CQ_exp,CP_exp,FM_exp
4,0.0015,,0.00015,
8,0.0030,,0.00032,
12,0.0046,,0.00060,
"""


def _write_temp_csv(content):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    f.write(content)
    f.close()
    return f.name


# --------------------------------------------------------------- metrics.py
def test_rmse_zero_for_identical_arrays():
    y = np.array([1.0, 2.0, 3.0])
    assert abs(rmse(y, y)) < 1e-12


def test_mae_zero_for_identical_arrays():
    y = np.array([1.0, 2.0, 3.0])
    assert abs(mae(y, y)) < 1e-12


def test_rmse_greater_or_equal_mae():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, 1.5, 3.5, 3.5])
    assert rmse(y_pred, y_true) >= mae(y_pred, y_true)


def test_mape_percentage_matches_hand_calculation():
    y_true = np.array([10.0])
    y_pred = np.array([11.0])
    assert abs(mape(y_pred, y_true) - 10.0) < 1e-9


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        rmse(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        mae(np.array([1.0, 2.0]), np.array([1.0]))


# ------------------------------------------------------------- validation.py
def test_load_experimental_data_missing_file_raises_data_required():
    with pytest.raises(FileNotFoundError, match="DATA REQUIRED"):
        load_experimental_data("/nonexistent/path/to/data.csv")


def test_load_experimental_data_missing_column_raises():
    bad_csv = "collective_deg,CT_exp\n4,0.001\n"
    path = _write_temp_csv(bad_csv)
    try:
        with pytest.raises(ValueError, match="missing required column"):
            load_experimental_data(path)
    finally:
        os.unlink(path)


def test_load_experimental_data_empty_file_raises():
    empty_csv = ",".join(REQUIRED_COLUMNS) + "\n"
    path = _write_temp_csv(empty_csv)
    try:
        with pytest.raises(ValueError, match="no data rows"):
            load_experimental_data(path)
    finally:
        os.unlink(path)


def test_load_experimental_data_derives_fm_when_missing():
    path = _write_temp_csv(_SYNTHETIC_CSV_NO_FM)
    try:
        df = load_experimental_data(path)
        assert not df["FM_exp"].isna().any()
        # Spot-check the derivation formula for the first row.
        expected_fm = (0.0015 ** 1.5) / (np.sqrt(2.0) * 0.00015)
        assert abs(df["FM_exp"].iloc[0] - expected_fm) < 1e-9
    finally:
        os.unlink(path)


def test_load_experimental_data_keeps_provided_fm():
    path = _write_temp_csv(_SYNTHETIC_CSV_WITH_FM)
    try:
        df = load_experimental_data(path)
        assert abs(df["FM_exp"].iloc[0] - 0.35) < 1e-12
    finally:
        os.unlink(path)


def test_run_bemt_at_experimental_points_adds_bemt_columns():
    path = _write_temp_csv(_SYNTHETIC_CSV_WITH_FM)
    try:
        cfg = load_config()
        df_exp = load_experimental_data(path)
        df = run_bemt_at_experimental_points(df_exp, cfg)
        for col in ["CT_bemt", "CQ_bemt", "CP_bemt", "FM_bemt", "bemt_converged"]:
            assert col in df.columns
        assert len(df) == len(df_exp)
        assert df["bemt_converged"].all()
        assert (df["CT_bemt"] > 0).all()
        assert (df["CP_bemt"] > 0).all()
    finally:
        os.unlink(path)


def test_compute_error_metrics_returns_expected_keys():
    path = _write_temp_csv(_SYNTHETIC_CSV_WITH_FM)
    try:
        cfg = load_config()
        df_exp = load_experimental_data(path)
        df = run_bemt_at_experimental_points(df_exp, cfg)
        metrics = compute_error_metrics(df)
        for key in ["CT_RMSE", "CT_MAE", "CP_RMSE", "CP_MAE"]:
            assert key in metrics
            assert metrics[key] >= 0.0
    finally:
        os.unlink(path)


def test_make_plots_creates_expected_files():
    path = _write_temp_csv(_SYNTHETIC_CSV_WITH_FM)
    try:
        cfg = load_config()
        df_exp = load_experimental_data(path)
        df = run_bemt_at_experimental_points(df_exp, cfg)
        with tempfile.TemporaryDirectory() as plots_dir:
            plot_paths = make_plots(df, plots_dir=plots_dir)
            assert len(plot_paths) == 3
            for p in plot_paths:
                assert os.path.exists(p)
                assert os.path.getsize(p) > 0
    finally:
        os.unlink(path)
