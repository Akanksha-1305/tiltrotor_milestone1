"""
test_phase4.py

Tests for studies/study_utils.py and the geometry-building functions in
solidity_study.py, taper_study.py, and twist_study.py.

Run with:  pytest tests/test_phase4.py -v
"""

import numpy as np
import pytest

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from studies.study_utils import run_sweep, make_sweep_plots, SweepPoint
from studies.solidity_study import build_geometries as build_solidity_geometries
from studies.taper_study import build_geometries as build_taper_geometries
from studies.twist_study import build_geometries as build_twist_geometries


_BASELINE_GEOM_CFG = dict(
    R=0.762, root_cutout=0.125, B=2, root_chord=0.0508, tip_chord=0.0508,
    twist_root_deg=0.0, twist_tip_deg=0.0,
)


def _standard_run_context():
    atmosphere = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    collective_rad = np.deg2rad(10.0)
    airfoil_config = {"model": "knight_hefner"}
    return atmosphere, Omega, collective_rad, airfoil_config


# ------------------------------------------------------------- study_utils.py
def test_run_sweep_returns_one_point_per_geometry():
    atmosphere, Omega, collective_rad, airfoil_config = _standard_run_context()
    geoms = [RotorGeometry(root_chord=c, tip_chord=c, **{k: v for k, v in
             _BASELINE_GEOM_CFG.items() if k not in ("root_chord", "tip_chord")})
             for c in [0.04, 0.05, 0.06]]
    points = run_sweep([0.04, 0.05, 0.06], geoms, atmosphere, Omega,
                       collective_rad, airfoil_config, n_stations=20)
    assert len(points) == 3
    assert all(isinstance(p, SweepPoint) for p in points)


def test_run_sweep_thrust_increases_with_chord():
    # Larger chord -> higher solidity -> more thrust at fixed collective.
    atmosphere, Omega, collective_rad, airfoil_config = _standard_run_context()
    chords = [0.04, 0.05, 0.06]
    geoms = [RotorGeometry(root_chord=c, tip_chord=c, **{k: v for k, v in
             _BASELINE_GEOM_CFG.items() if k not in ("root_chord", "tip_chord")})
             for c in chords]
    points = run_sweep(chords, geoms, atmosphere, Omega, collective_rad,
                       airfoil_config, n_stations=20)
    thrusts = [p.T for p in points]
    assert thrusts == sorted(thrusts)


def test_run_sweep_rejects_mismatched_lengths():
    atmosphere, Omega, collective_rad, airfoil_config = _standard_run_context()
    geoms = [RotorGeometry(**_BASELINE_GEOM_CFG)]
    with pytest.raises(ValueError):
        run_sweep([1, 2, 3], geoms, atmosphere, Omega, collective_rad, airfoil_config)


def test_sweep_point_thrust_over_power_ratio():
    p = SweepPoint(variable_value=1.0, T=100.0, P=500.0, CT=0.01, CP=0.001,
                   FM=0.5, all_converged=True)
    assert abs(p.T_over_P - 0.2) < 1e-12


def test_sweep_point_thrust_over_power_nan_when_power_zero():
    p = SweepPoint(variable_value=1.0, T=100.0, P=0.0, CT=0.01, CP=0.0,
                   FM=float("nan"), all_converged=True)
    assert np.isnan(p.T_over_P)


def test_make_sweep_plots_creates_three_files(tmp_path_factory=None):
    import tempfile, os
    atmosphere, Omega, collective_rad, airfoil_config = _standard_run_context()
    chords = [0.04, 0.05, 0.06, 0.07]
    geoms = [RotorGeometry(root_chord=c, tip_chord=c, **{k: v for k, v in
             _BASELINE_GEOM_CFG.items() if k not in ("root_chord", "tip_chord")})
             for c in chords]
    points = run_sweep(chords, geoms, atmosphere, Omega, collective_rad,
                       airfoil_config, n_stations=20)
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = make_sweep_plots(points, "Chord", "m", "unit_test_study", tmpdir)
        assert len(paths) == 3
        for p in paths:
            assert os.path.exists(p)
            assert os.path.getsize(p) > 0


# --------------------------------------------------------- solidity_study.py
def test_solidity_geometries_scale_chord_and_solidity():
    factors = [0.5, 1.0, 1.5]
    geoms, solidities = build_solidity_geometries(_BASELINE_GEOM_CFG, factors)
    assert len(geoms) == 3
    # Chord should scale linearly with the factor.
    assert abs(geoms[0].root_chord - 0.5 * _BASELINE_GEOM_CFG["root_chord"]) < 1e-9
    assert abs(geoms[2].root_chord - 1.5 * _BASELINE_GEOM_CFG["root_chord"]) < 1e-9
    # Solidity should increase monotonically with chord scale factor.
    assert solidities == sorted(solidities)
    # Blade stays rectangular (untapered) -- taper ratio always 1.0.
    for g in geoms:
        assert abs(g.taper_ratio - 1.0) < 1e-9


def test_solidity_geometries_hold_blade_number_and_radius_fixed():
    geoms, _ = build_solidity_geometries(_BASELINE_GEOM_CFG, [0.8, 1.0, 1.2])
    for g in geoms:
        assert g.B == _BASELINE_GEOM_CFG["B"]
        assert abs(g.R - _BASELINE_GEOM_CFG["R"]) < 1e-9


# ------------------------------------------------------------ taper_study.py
def test_taper_geometries_hold_root_chord_fixed():
    ratios = [0.5, 1.0, 1.5]
    geoms = build_taper_geometries(_BASELINE_GEOM_CFG, ratios)
    for g in geoms:
        assert abs(g.root_chord - _BASELINE_GEOM_CFG["root_chord"]) < 1e-9


def test_taper_geometries_achieve_target_ratio():
    ratios = [0.5, 0.75, 1.0, 1.25, 1.5]
    geoms = build_taper_geometries(_BASELINE_GEOM_CFG, ratios)
    for g, ratio in zip(geoms, ratios):
        assert abs(g.taper_ratio - ratio) < 1e-9


# ------------------------------------------------------------ twist_study.py
def test_twist_geometries_hold_root_twist_at_zero():
    values = [0.0, -4.0, -8.0]
    geoms = build_twist_geometries(_BASELINE_GEOM_CFG, values)
    for g in geoms:
        assert abs(np.rad2deg(g.twist_root_rad)) < 1e-9


def test_twist_geometries_sign_convention_matches_total_twist_property():
    # twist_root fixed at 0, so total_twist_deg (root - tip) should equal
    # -twist_tip_deg for every case -- this is the exact relationship the
    # study script's own internal assertion checks; verified independently
    # here as a regression test for the sign-convention bug found earlier.
    values = [0.0, -4.0, -8.0, -12.0]
    geoms = build_twist_geometries(_BASELINE_GEOM_CFG, values)
    for g, twist_tip_deg in zip(geoms, values):
        assert abs(g.total_twist_deg - (-twist_tip_deg)) < 1e-9


def test_twist_geometries_washout_reduces_thrust_at_fixed_collective():
    # Regression test for the study's core physical claim: at fixed
    # collective (applied at the twist_root=0 station), more washout
    # (more negative twist_tip_deg) should reduce net thrust.
    atmosphere, Omega, collective_rad, airfoil_config = _standard_run_context()
    values = [0.0, -4.0, -8.0]
    geoms = build_twist_geometries(_BASELINE_GEOM_CFG, values)
    points = run_sweep(values, geoms, atmosphere, Omega, collective_rad,
                       airfoil_config, n_stations=25)
    thrusts = [p.T for p in points]
    assert thrusts == sorted(thrusts, reverse=True), \
        "Thrust should decrease as washout (more negative twist) increases"
