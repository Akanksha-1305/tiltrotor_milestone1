"""
test_phase6.py

Tests for studies/hover_maps.py, studies/forward_flight_maps.py, and
studies/rotor_benchmarking.py.

Run with:  pytest tests/test_phase6.py -v
"""

import os
import tempfile

import numpy as np
import pytest

from studies.hover_maps import (
    load_design as hover_load_design, build_geometry as hover_build_geometry,
    sweep_condition, max_hover_gross_weight, G,
)
from studies.forward_flight_maps import (
    load_design as ff_load_design, build_geometry as ff_build_geometry,
    sweep_J,
)
from studies.rotor_benchmarking import (
    load_data as bench_load_data, our_design_metrics, xv15_metrics, v22_metrics,
)
from src.atmosphere import isa_atmosphere


def _require_derived_design():
    """Phase 6 needs config/aircraft_derived.yaml (Phase 5 output). If a
    prior test run left it missing, regenerate it rather than skip --
    these tests should be self-contained given the repo's config files."""
    try:
        return hover_load_design()
    except FileNotFoundError:
        import studies.rotor_design as rd
        rd.main()
        return hover_load_design()


# ----------------------------------------------------------------- hover_maps
def test_hover_sweep_returns_expected_length():
    aircraft_cfg, derived = _require_derived_design()
    geometry = hover_build_geometry(derived)
    Omega = derived["rpm_schedule"]["hover_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    from studies.hover_maps import COLLECTIVE_SWEEP_DEG
    sweep = sweep_condition(geometry, atm, Omega, aircraft_cfg["airfoil"],
                            aircraft_cfg["numerics"]["n_stations"],
                            aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                            aircraft_cfg["mach_limit"]["mach_max"])
    assert len(sweep["T"]) == len(COLLECTIVE_SWEEP_DEG)
    assert len(sweep["feasible"]) == len(COLLECTIVE_SWEEP_DEG)


def test_hover_sweep_thrust_increases_with_collective():
    aircraft_cfg, derived = _require_derived_design()
    geometry = hover_build_geometry(derived)
    Omega = derived["rpm_schedule"]["hover_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    sweep = sweep_condition(geometry, atm, Omega, aircraft_cfg["airfoil"],
                            aircraft_cfg["numerics"]["n_stations"],
                            aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                            aircraft_cfg["mach_limit"]["mach_max"])
    assert np.all(np.diff(sweep["T"]) > 0)


def test_hover_sweep_less_dense_altitude_gives_less_thrust():
    aircraft_cfg, derived = _require_derived_design()
    geometry = hover_build_geometry(derived)
    Omega = derived["rpm_schedule"]["hover_rpm"] * 2 * np.pi / 60.0
    atm_sea = isa_atmosphere(0.0, 0.0)
    atm_hot_high = isa_atmosphere(1500.0, 20.0)
    sweep_sea = sweep_condition(geometry, atm_sea, Omega, aircraft_cfg["airfoil"],
                                aircraft_cfg["numerics"]["n_stations"],
                                aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                                aircraft_cfg["mach_limit"]["mach_max"])
    sweep_hh = sweep_condition(geometry, atm_hot_high, Omega, aircraft_cfg["airfoil"],
                               aircraft_cfg["numerics"]["n_stations"],
                               aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                               aircraft_cfg["mach_limit"]["mach_max"])
    # Same collective, lower density -> less thrust CAPABILITY. This
    # only holds as a simple "<" comparison in the positive-thrust
    # (physically meaningful, feasible-operating) region -- at collective
    # settings low enough to give NEGATIVE thrust, thinner air gives a
    # SMALLER-MAGNITUDE negative thrust (less negative, i.e. numerically
    # larger), which is still "less thrust capability" but fails a naive
    # "<" check. Restrict the comparison to where sea-level thrust is
    # positive, which is the only region this claim is meant to describe.
    positive_thrust_mask = sweep_sea["T"] > 0
    assert positive_thrust_mask.sum() > 5, "expected several positive-thrust points to compare"
    assert np.all(sweep_hh["T"][positive_thrust_mask] < sweep_sea["T"][positive_thrust_mask])


def test_max_hover_gross_weight_returns_none_if_infeasible_everywhere():
    fake_sweep = {"feasible": np.array([False, False, False]),
                  "T": np.array([1.0, 2.0, 3.0]), "P": np.array([1.0, 2.0, 3.0])}
    W, reason = max_hover_gross_weight(fake_sweep, installed_power_total_W=1e6,
                                       drivetrain_efficiency=0.95)
    assert W is None
    assert "infeasible" in reason


def test_max_hover_gross_weight_power_limited_case():
    # Two feasible points; only the lower-thrust one fits under a tight
    # power budget -- must be correctly identified as power-limited.
    fake_sweep = {"feasible": np.array([True, True]),
                  "T": np.array([1000.0, 2000.0]), "P": np.array([500.0, 5000.0])}
    W, reason = max_hover_gross_weight(fake_sweep, installed_power_total_W=2000.0,
                                       drivetrain_efficiency=1.0)
    assert W is not None
    assert abs(W - 2.0 * 1000.0 / G) < 1e-6
    assert reason == "power-limited"


def test_max_hover_gross_weight_stall_limited_case():
    # Power budget generous enough that the highest-thrust feasible
    # point is reachable -- must be identified as stall/Mach-limited,
    # not power-limited.
    fake_sweep = {"feasible": np.array([True, True]),
                  "T": np.array([1000.0, 2000.0]), "P": np.array([500.0, 900.0])}
    W, reason = max_hover_gross_weight(fake_sweep, installed_power_total_W=1e6,
                                       drivetrain_efficiency=1.0)
    assert reason == "stall/Mach-limited"
    assert abs(W - 2.0 * 2000.0 / G) < 1e-6


# ------------------------------------------------------------ forward_flight
def test_forward_flight_sweep_zero_thrust_line_crosses():
    aircraft_cfg, derived = _require_derived_design()
    geometry = ff_build_geometry(derived)
    Omega = derived["rpm_schedule"]["cruise_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    sweep = sweep_J(0.5, geometry, atm, Omega, aircraft_cfg["airfoil"],
                    aircraft_cfg["numerics"]["n_stations"],
                    aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                    aircraft_cfg["mach_limit"]["mach_max"])
    # CT_prop should be monotonically increasing with collective (more
    # pitch -> more thrust), same underlying physics as the hover case.
    assert np.all(np.diff(sweep["CT_prop"]) > 0)


def test_forward_flight_best_point_has_valid_efficiency_when_feasible():
    aircraft_cfg, derived = _require_derived_design()
    geometry = ff_build_geometry(derived)
    Omega = derived["rpm_schedule"]["cruise_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    sweep = sweep_J(1.5, geometry, atm, Omega, aircraft_cfg["airfoil"],
                    aircraft_cfg["numerics"]["n_stations"],
                    aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                    aircraft_cfg["mach_limit"]["mach_max"])
    assert sweep["best_point"] is not None
    assert 0.0 < sweep["best_point"]["eta"] < 1.0


def test_forward_flight_advance_ratio_scales_velocity():
    aircraft_cfg, derived = _require_derived_design()
    geometry = ff_build_geometry(derived)
    Omega = derived["rpm_schedule"]["cruise_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    sweep_low = sweep_J(0.5, geometry, atm, Omega, aircraft_cfg["airfoil"], 20,
                        aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                        aircraft_cfg["mach_limit"]["mach_max"])
    sweep_high = sweep_J(1.0, geometry, atm, Omega, aircraft_cfg["airfoil"], 20,
                         aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
                         aircraft_cfg["mach_limit"]["mach_max"])
    assert sweep_high["V_axial"] > sweep_low["V_axial"]
    assert abs(sweep_high["V_axial"] / sweep_low["V_axial"] - 2.0) < 1e-9


# --------------------------------------------------------------- benchmarking
def test_our_design_metrics_reasonable_ranges():
    derived, comparable = bench_load_data()
    ours = our_design_metrics(derived)
    assert 0.0 < ours["solidity"] < 1.0
    assert ours["disk_loading_N_m2"] > 0.0
    assert 0.0 < ours["tip_mach"] < 1.0
    assert 0.0 < ours["FM"] < 1.0


def test_xv15_metrics_disk_loading_matches_hand_calc():
    derived, comparable = bench_load_data()
    xv15 = xv15_metrics(comparable)
    x = comparable["xv15"]
    W = x["gross_mass_kg"] * G
    expected_DL = (W / 2.0) / (np.pi * x["R_m"] ** 2)
    assert abs(xv15["disk_loading_N_m2"] - expected_DL) < 1e-6


def test_v22_metrics_solidity_deliberately_omitted():
    derived, comparable = bench_load_data()
    v22 = v22_metrics(comparable)
    # Regression check for the documented decision NOT to derive V-22
    # solidity from an ambiguous spec-sheet field.
    assert v22["solidity"] is None


def test_v22_tip_mach_matches_hand_calc():
    derived, comparable = bench_load_data()
    v22 = v22_metrics(comparable)
    expected = comparable["v22"]["hover_tip_speed_m_s"] / 340.29
    assert abs(v22["tip_mach"] - expected) < 1e-9
