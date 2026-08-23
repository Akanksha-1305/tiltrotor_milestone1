"""
test_phase2.py

Tests for the Phase 2 additions: axial forward-flight extension of
bemt.py, the limits.py stall/Mach/convergence checks, and the
performance.py coefficient conversions.

Run with:  pytest tests/test_phase2.py -v
"""

import numpy as np
import pytest

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover, solve_rotor_axial_flow
from src.limits import check_stall, check_tip_mach, check_convergence, evaluate_limits
from src.performance import (
    advance_ratio,
    rotor_to_propeller_coefficients,
    propeller_coefficients_from_dimensional,
    propulsive_efficiency_from_coefficients,
)


def _validation_geometry():
    return RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508)


def _standard_setup():
    geom = _validation_geometry()
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    airfoil_cfg = {"model": "knight_hefner"}
    return geom, atm, Omega, airfoil_cfg


# --------------------------------------------------------- forward flight
def test_axial_flight_hover_matches_v_axial_zero():
    # solve_rotor_hover should be numerically identical to
    # solve_rotor_axial_flow(..., V_axial=0.0) since it's a thin wrapper.
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    r1 = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, n_stations=25)
    r2 = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg,
                                V_axial=0.0, n_stations=25)
    assert abs(r1.T - r2.T) < 1e-9
    assert abs(r1.P - r2.P) < 1e-9


def test_axial_flight_eta_is_nan_in_hover():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, n_stations=25)
    assert np.isnan(result.eta_propulsive)


def test_axial_flight_produces_bounded_propulsive_efficiency():
    # At a sensible collective/forward-speed combination, propulsive
    # efficiency should be a positive fraction less than 1.
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0), airfoil_cfg,
                                    V_axial=10.0, n_stations=25)
    assert result.T > 0.0
    assert 0.0 < result.eta_propulsive < 1.0


def test_axial_flight_high_forward_speed_can_reduce_or_reverse_thrust():
    # Physical sanity, not a bug: raising V_axial while holding
    # collective fixed increases phi and can drive alpha (and hence
    # thrust) down or negative -- this is expected propeller physics
    # (need more collective/pitch for higher axial speed).
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    low_V = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0), airfoil_cfg,
                                    V_axial=5.0, n_stations=25)
    high_V = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0), airfoil_cfg,
                                     V_axial=20.0, n_stations=25)
    assert high_V.T < low_V.T


def test_axial_flight_rejects_nonpositive_omega():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    with pytest.raises(ValueError):
        solve_rotor_axial_flow(geom, atm, Omega=0.0, collective_rad=0.1,
                               airfoil_config=airfoil_cfg, V_axial=10.0)


# --------------------------------------------------------------- limits.py
def test_stall_check_flags_high_alpha_stations():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(20.0), airfoil_cfg, n_stations=25)
    report = check_stall(result, alpha_stall_deg=12.0)
    assert report.any_stalled
    assert report.n_stalled > 0
    assert 0.0 < report.fraction_stalled <= 1.0


def test_stall_check_clean_at_benign_collective():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(6.0), airfoil_cfg, n_stations=25)
    report = check_stall(result, alpha_stall_deg=12.0)
    assert not report.any_stalled


def test_mach_check_flags_high_rpm():
    geom, atm, airfoil_cfg = _validation_geometry(), isa_atmosphere(0.0, 0.0), {"model": "knight_hefner"}
    Omega_fast = 8000.0 * 2 * np.pi / 60.0
    result = solve_rotor_hover(geom, atm, Omega_fast, np.deg2rad(4.0), airfoil_cfg, n_stations=25)
    report = check_tip_mach(result, mach_limit=0.85)
    assert report.limit_exceeded
    assert report.tip_mach > 0.85


def test_mach_check_clean_at_benign_rpm():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, n_stations=25)
    report = check_tip_mach(result, mach_limit=0.85)
    assert not report.limit_exceeded


def test_convergence_check_reports_all_converged_for_benign_case():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, n_stations=25)
    report = check_convergence(result)
    assert report.all_converged
    assert report.n_non_converged == 0


def test_evaluate_limits_feasible_for_benign_case():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, n_stations=25)
    report = evaluate_limits(result, alpha_stall_deg=12.0, mach_limit=0.85)
    assert report.feasible
    assert report.first_violated_constraint() is None


def test_evaluate_limits_infeasible_and_names_first_violation():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(20.0), airfoil_cfg, n_stations=25)
    report = evaluate_limits(result, alpha_stall_deg=12.0, mach_limit=0.85)
    assert not report.feasible
    assert report.first_violated_constraint() == "STALL_LIMIT_EXCEEDED"


# ----------------------------------------------------------- performance.py
def test_advance_ratio_zero_at_zero_forward_speed():
    geom = _validation_geometry()
    Omega = 1200.0 * 2 * np.pi / 60.0
    J = advance_ratio(V_axial=0.0, Omega=Omega, R=geom.R)
    assert abs(J) < 1e-12


def test_advance_ratio_rejects_nonpositive_omega_or_radius():
    with pytest.raises(ValueError):
        advance_ratio(10.0, Omega=0.0, R=0.762)
    with pytest.raises(ValueError):
        advance_ratio(10.0, Omega=100.0, R=0.0)


def test_propeller_coefficient_conversion_matches_first_principles():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    result = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0), airfoil_cfg,
                                     V_axial=10.0, n_stations=25)
    CT_a, CP_a = rotor_to_propeller_coefficients(result.CT, result.CP)
    CT_b, CP_b = propeller_coefficients_from_dimensional(
        result.T, result.P, atm.rho, Omega, geom.R)
    assert abs(CT_a - CT_b) < 1e-9
    assert abs(CP_a - CP_b) < 1e-9


def test_propulsive_efficiency_from_coefficients_matches_bemt():
    geom, atm, Omega, airfoil_cfg = _standard_setup()
    V_axial = 10.0
    result = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0), airfoil_cfg,
                                     V_axial=V_axial, n_stations=25)
    J = advance_ratio(V_axial, Omega, geom.R)
    CT_prop, CP_prop = rotor_to_propeller_coefficients(result.CT, result.CP)
    eta = propulsive_efficiency_from_coefficients(CT_prop, CP_prop, J)
    assert abs(eta - result.eta_propulsive) < 1e-9


def test_propulsive_efficiency_nan_when_cp_nonpositive():
    eta = propulsive_efficiency_from_coefficients(CT_prop=0.01, CP_prop=0.0, J=0.3)
    assert np.isnan(eta)
