"""
test_phase8.py

Tests for the Phase 8 additions: src/propulsion.py's v2 (flat-rated
power, partial-power SFC) functions, src/drag.py, and the three
parametric sweep scripts (fuel_burn_vs_weight, endurance_vs_weight,
range_vs_speed).

Run with:  pytest tests/test_phase8.py -v
"""

import numpy as np
import pytest

from src.atmosphere import isa_atmosphere
from src.propulsion import (
    power_available_W_v2, sfc_partial_power_correction, fuel_flow_kg_s_v2,
    FLAT_RATE_DELTA_ISA_THRESHOLD_K, DEFAULT_CRITICAL_ALTITUDE_M,
)
from src.drag import parasite_drag_N, FLAT_PLATE_AREA_M2


# --------------------------------------------------------- propulsion.py v2
def test_power_v2_equals_rated_at_standard_conditions():
    atm = isa_atmosphere(0.0, 0.0)
    P0 = 1_000_000.0
    P = power_available_W_v2(atm, P0)
    assert abs(P - P0) / P0 < 1e-3


def test_power_v2_flat_below_corner_point():
    # Below the ISA+15 corner and below critical altitude, power should
    # stay at the rated value regardless of temperature offset.
    atm_isa10 = isa_atmosphere(0.0, 10.0)
    P0 = 1_000_000.0
    P = power_available_W_v2(atm_isa10, P0)
    assert abs(P - P0) / P0 < 1e-3


def test_power_v2_lapses_above_corner_point():
    atm_hot = isa_atmosphere(0.0, FLAT_RATE_DELTA_ISA_THRESHOLD_K + 10.0)
    P0 = 1_000_000.0
    P = power_available_W_v2(atm_hot, P0)
    assert P < P0


def test_power_v2_lapses_above_critical_altitude():
    atm_high = isa_atmosphere(DEFAULT_CRITICAL_ALTITUDE_M + 2000.0, 0.0)
    P0 = 1_000_000.0
    P = power_available_W_v2(atm_high, P0)
    assert P < P0


def test_power_v2_rejects_nonpositive_installed_power():
    atm = isa_atmosphere(0.0, 0.0)
    with pytest.raises(ValueError):
        power_available_W_v2(atm, 0.0)


def test_sfc_correction_at_cited_anchor_points():
    assert abs(sfc_partial_power_correction(1.0) - 1.0) < 1e-9
    assert abs(sfc_partial_power_correction(0.20) - 1.6) < 1e-9


def test_sfc_correction_monotonically_decreases_toward_rated_power():
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    corrections = [sfc_partial_power_correction(f) for f in fractions]
    assert all(c1 >= c2 for c1, c2 in zip(corrections, corrections[1:]))


def test_sfc_correction_flat_above_rated_power():
    assert sfc_partial_power_correction(1.0) == sfc_partial_power_correction(1.5)


def test_fuel_flow_v2_matches_manual_calc_at_rated_power():
    P0 = 1_000_000.0
    sfc = 0.279
    ff = fuel_flow_kg_s_v2(P0, P0, sfc)
    expected = sfc * (P0 / 1000.0) / 3600.0  # correction=1.0 at 100% power
    assert abs(ff - expected) < 1e-9


def test_fuel_flow_v2_partial_power_exceeds_naive_linear_scaling():
    # At 20% power, fuel flow should be MORE than 20% of full-power fuel
    # flow, because of the SFC penalty (not simply proportional to power).
    P0 = 1_000_000.0
    sfc = 0.279
    ff_full = fuel_flow_kg_s_v2(P0, P0, sfc)
    ff_20pct = fuel_flow_kg_s_v2(0.2 * P0, P0, sfc)
    assert ff_20pct > 0.2 * ff_full


def test_fuel_flow_v2_rejects_negative_power():
    with pytest.raises(ValueError):
        fuel_flow_kg_s_v2(-100.0, 1000.0)


def test_fuel_flow_v2_rejects_nonpositive_rated_power():
    with pytest.raises(ValueError):
        fuel_flow_kg_s_v2(100.0, 0.0)


# -------------------------------------------------------------------- drag.py
def test_parasite_drag_zero_at_zero_speed():
    atm = isa_atmosphere(0.0, 0.0)
    assert parasite_drag_N(0.0, atm.rho) == 0.0


def test_parasite_drag_scales_with_v_squared():
    atm = isa_atmosphere(0.0, 0.0)
    D1 = parasite_drag_N(30.0, atm.rho)
    D2 = parasite_drag_N(60.0, atm.rho)
    assert abs(D2 / D1 - 4.0) < 1e-9


def test_parasite_drag_matches_hand_calc():
    rho = 1.225
    V = 50.0
    D = parasite_drag_N(V, rho, FLAT_PLATE_AREA_M2)
    expected = 0.5 * rho * V ** 2 * FLAT_PLATE_AREA_M2
    assert abs(D - expected) < 1e-9


def test_parasite_drag_rejects_negative_speed():
    with pytest.raises(ValueError):
        parasite_drag_N(-10.0, 1.225)


def test_parasite_drag_rejects_nonpositive_density():
    with pytest.raises(ValueError):
        parasite_drag_N(50.0, 0.0)


# ---------------------------------------------------------- mission.py drag
def test_run_mission_flat_plate_drag_gives_higher_thrust_than_L_over_D():
    # Regression test for the Phase 8 finding: at this design's cruise
    # point, the cited flat-plate-area drag model demands MORE thrust
    # (and hence power) than the Phase 7 L/D=8 assumption did -- this
    # was the root cause of a demonstration-mission failure caught while
    # building this phase, and should not silently regress. This crossover
    # is speed-dependent (parasite drag grows with V^2, the L/D-based
    # thrust does not), so the test speed (75 m/s) is deliberately chosen
    # above the crossover point (~53 m/s at this aircraft's weight) --
    # verified by hand calculation, not assumed.
    from src.geometry import RotorGeometry
    from src.mission import run_mission

    geometry = RotorGeometry(R=3.83, root_cutout=0.575, B=4,
                             root_chord=0.2611, tip_chord=0.2089,
                             twist_root_deg=0.0, twist_tip_deg=-12.0)
    common_kwargs = dict(
        geometry=geometry, RPM_hover=509.1, RPM_cruise=407.3,
        empty_mass_kg=2610.0, initial_fuel_kg=1440.0, initial_payload_kg=300.0,
        airfoil_config={"model": "knight_hefner"}, alpha_stall_deg=12.0,
        mach_limit=0.85, delta_isa_K=0.0, installed_power_sea_level_W=1_137_100.0,
        drivetrain_efficiency=0.95, sfc_kg_per_kWh=0.279, reserve_fuel_fraction=0.2,
        L_over_D=8.0, cruise_airspeed_m_s=75.0, headwind_m_s=0.0, dt_s=30.0,
        n_stations=20, hover_collective_bracket_deg=(4.0, 40.0),
        cruise_collective_bracket_deg=(10.0, 65.0),
        hover_collective_limits_deg=(14.0, 28.0), cruise_collective_limits_deg=(10.0, 65.0),
    )
    segments = [{"type": "cruise", "label": "test cruise", "duration_s": 30.0,
                "altitude_m": 0.0}]

    rows_flat, _ = run_mission(segments=segments, drag_model="flat_plate", **common_kwargs)
    rows_LD, _ = run_mission(segments=segments, drag_model="L_over_D", **common_kwargs)

    assert len(rows_flat) >= 1 and len(rows_LD) >= 1
    assert rows_flat[0]["T_per_rotor_N"] > rows_LD[0]["T_per_rotor_N"]


def test_run_mission_rejects_unknown_drag_model():
    from src.geometry import RotorGeometry
    from src.mission import run_mission

    geometry = RotorGeometry(R=3.83, root_cutout=0.575, B=4,
                             root_chord=0.2611, tip_chord=0.2089,
                             twist_root_deg=0.0, twist_tip_deg=-12.0)
    segments = [{"type": "cruise", "label": "test cruise", "duration_s": 30.0,
                "altitude_m": 0.0}]
    with pytest.raises(ValueError):
        run_mission(
            segments=segments, geometry=geometry, RPM_hover=509.1, RPM_cruise=407.3,
            empty_mass_kg=2610.0, initial_fuel_kg=1440.0, initial_payload_kg=300.0,
            airfoil_config={"model": "knight_hefner"}, alpha_stall_deg=12.0,
            mach_limit=0.85, delta_isa_K=0.0, installed_power_sea_level_W=1_137_100.0,
            drivetrain_efficiency=0.95, sfc_kg_per_kWh=0.279, reserve_fuel_fraction=0.2,
            L_over_D=8.0, cruise_airspeed_m_s=50.0, headwind_m_s=0.0, dt_s=30.0,
            n_stations=20, hover_collective_bracket_deg=(4.0, 40.0),
            cruise_collective_bracket_deg=(10.0, 65.0),
            hover_collective_limits_deg=(14.0, 28.0), cruise_collective_limits_deg=(10.0, 65.0),
            drag_model="not_a_real_model",
        )


# ------------------------------------------------------- parametric sweeps
def _require_derived_design():
    import os
    from studies.fuel_burn_vs_weight import load_configs, DERIVED_PATH
    try:
        return load_configs()
    except FileNotFoundError:
        import studies.rotor_design as rd
        rd.main()
        return load_configs()


def test_fuel_burn_vs_weight_increases_with_weight():
    from studies.fuel_burn_vs_weight import (
        build_geometry, trim_collective_for_thrust, G,
    )
    from src.atmosphere import isa_atmosphere
    from src.bemt import solve_rotor_axial_flow
    from src.propulsion import power_available_W_v2, fuel_flow_kg_s_v2

    aircraft_cfg, derived, mission_cfg = _require_derived_design()
    geometry = build_geometry(derived)
    Omega = derived["rpm_schedule"]["hover_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)
    installed_power = derived["power_estimate"]["installed_power_estimate_W"]

    burns = []
    for W_kg in [3500.0, 4000.0, 4500.0]:
        T_target = W_kg * G / 2.0
        c = trim_collective_for_thrust(geometry, atm, Omega, T_target,
                                       aircraft_cfg["airfoil"], 20)
        r = solve_rotor_axial_flow(geometry, atm, Omega, np.deg2rad(c),
                                   aircraft_cfg["airfoil"], V_axial=0.0, n_stations=20)
        P_total = 2 * r.P / 0.95
        ff = fuel_flow_kg_s_v2(P_total, installed_power, 0.279)
        burns.append(ff)
    assert burns == sorted(burns)


def test_range_vs_speed_trim_finder_matches_manual_brentq():
    from studies.range_vs_speed import trim_collective_for_cruise_thrust, build_geometry
    from src.atmosphere import isa_atmosphere
    from src.bemt import solve_rotor_axial_flow

    aircraft_cfg, derived, mission_cfg = _require_derived_design()
    geometry = build_geometry(derived)
    Omega = derived["rpm_schedule"]["cruise_rpm"] * 2 * np.pi / 60.0
    atm = isa_atmosphere(0.0, 0.0)

    c = trim_collective_for_cruise_thrust(
        geometry, atm, Omega, T_target=5000.0, airfoil_config=aircraft_cfg["airfoil"],
        n_stations=20, V_axial=30.0)
    assert c is not None
    r = solve_rotor_axial_flow(geometry, atm, Omega, np.deg2rad(c),
                               aircraft_cfg["airfoil"], V_axial=30.0, n_stations=20)
    assert abs(r.T - 5000.0) < 5.0
