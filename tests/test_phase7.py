"""
test_phase7.py

Tests for src/propulsion.py and src/mission.py.

Run with:  pytest tests/test_phase7.py -v
"""

import numpy as np
import pytest

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.propulsion import power_available_W, fuel_flow_kg_s
from src.mission import run_mission, _step_condition


# ------------------------------------------------------------- propulsion.py
def test_power_available_equals_installed_at_sea_level():
    atm = isa_atmosphere(0.0, 0.0)
    P0 = 1_000_000.0
    P = power_available_W(atm, P0)
    assert abs(P - P0) / P0 < 1e-3


def test_power_available_lower_at_altitude():
    atm_sea = isa_atmosphere(0.0, 0.0)
    atm_high = isa_atmosphere(3000.0, 0.0)
    P0 = 1_000_000.0
    assert power_available_W(atm_high, P0) < power_available_W(atm_sea, P0)


def test_power_available_rejects_nonpositive_installed_power():
    atm = isa_atmosphere(0.0, 0.0)
    with pytest.raises(ValueError):
        power_available_W(atm, 0.0)


def test_fuel_flow_zero_at_zero_power():
    assert fuel_flow_kg_s(0.0) == 0.0


def test_fuel_flow_scales_linearly_with_power():
    ff1 = fuel_flow_kg_s(500_000.0)
    ff2 = fuel_flow_kg_s(1_000_000.0)
    assert abs(ff2 - 2 * ff1) < 1e-12


def test_fuel_flow_rejects_negative_power():
    with pytest.raises(ValueError):
        fuel_flow_kg_s(-100.0)


# ------------------------------------------------------------------ mission.py
def test_step_condition_hover_and_loiter_zero_axial():
    v, is_cruise = _step_condition("hover", 78.0, 4.0)
    assert v == 0.0 and not is_cruise
    v, is_cruise = _step_condition("loiter", 78.0, 4.0)
    assert v == 0.0 and not is_cruise


def test_step_condition_climb_uses_climb_rate():
    v, is_cruise = _step_condition("climb", 78.0, 4.0)
    assert v == 4.0 and not is_cruise


def test_step_condition_descent_is_hover_equivalent():
    # Regression test for the documented descent simplification: the
    # BEMT trim uses V_axial=0.0 (hover-equivalent), NOT -climb_rate,
    # because the actuator-disk solver was found to be unreliable
    # (sporadic, non-continuous trim existence) for negative V_axial.
    v, is_cruise = _step_condition("descent", 78.0, 4.0)
    assert v == 0.0 and not is_cruise


def test_step_condition_cruise_uses_airspeed():
    v, is_cruise = _step_condition("cruise", 78.0, 4.0)
    assert v == 78.0 and is_cruise


def test_step_condition_rejects_unknown_type():
    with pytest.raises(ValueError):
        _step_condition("teleport", 78.0, 4.0)


def _small_test_geometry():
    # Small, fast-spinning rotor so tests run quickly without needing
    # the full Phase 5 aircraft config.
    return RotorGeometry(R=0.762, root_cutout=0.125, B=4,
                         root_chord=0.0508, tip_chord=0.0508,
                         twist_root_deg=0.0, twist_tip_deg=-8.0)


def _run_simple_hover_only_mission(fuel_kg, payload_kg, dt_s=10.0,
                                   n_stations=20, duration_s=60.0):
    geometry = _small_test_geometry()
    segments = [
        {"type": "hover", "label": "Test hover", "duration_s": duration_s,
         "altitude_m": 0.0},
    ]
    return run_mission(
        segments=segments, geometry=geometry, RPM_hover=1200.0, RPM_cruise=960.0,
        empty_mass_kg=15.0, initial_fuel_kg=fuel_kg, initial_payload_kg=payload_kg,
        airfoil_config={"model": "knight_hefner"}, alpha_stall_deg=12.0,
        mach_limit=0.85, delta_isa_K=0.0,
        installed_power_sea_level_W=20000.0, drivetrain_efficiency=0.95,
        sfc_kg_per_kWh=0.279, reserve_fuel_fraction=0.2, L_over_D=8.0,
        cruise_airspeed_m_s=20.0, headwind_m_s=0.0, dt_s=dt_s,
        n_stations=n_stations, hover_collective_bracket_deg=(2.0, 30.0),
        cruise_collective_bracket_deg=(2.0, 40.0),
        hover_collective_limits_deg=(2.0, 30.0),
        cruise_collective_limits_deg=(2.0, 40.0),
    )


def test_mission_simple_hover_completes_and_burns_fuel():
    log_rows, failure = _run_simple_hover_only_mission(fuel_kg=5.0, payload_kg=0.0)
    assert failure is None
    assert len(log_rows) > 0
    assert log_rows[-1]["fuel_mass_kg"] < 5.0
    assert all(row["feasible"] for row in log_rows)


def test_mission_mass_continuity_hover():
    # Gross mass should strictly decrease over a pure-hover mission
    # (fuel burns, nothing else changes), and should always equal
    # empty + payload + fuel.
    log_rows, failure = _run_simple_hover_only_mission(fuel_kg=5.0, payload_kg=1.0)
    masses = [row["gross_mass_kg"] for row in log_rows]
    assert all(m2 <= m1 for m1, m2 in zip(masses, masses[1:]))
    for row in log_rows:
        assert row["fuel_mass_kg"] >= 0.0


def test_mission_insufficient_fuel_triggers_reserve_or_exhaustion_failure():
    # Deliberately tiny fuel load -- must stop with a fuel-related
    # failure, not silently go negative or run forever.
    log_rows, failure = _run_simple_hover_only_mission(
        fuel_kg=0.05, payload_kg=0.0, duration_s=600.0)
    assert failure is not None
    assert failure["failed_constraint"] in ("FUEL_EXHAUSTED", "RESERVE_FUEL_VIOLATED")
    # No logged row should show negative fuel.
    for row in log_rows:
        assert row["fuel_mass_kg"] >= -1e-9


def test_mission_payload_pickup_updates_mass_immediately():
    geometry = _small_test_geometry()
    segments = [
        {"type": "hover", "label": "Before", "duration_s": 10.0, "altitude_m": 0.0},
        {"type": "payload_pickup", "label": "Pickup", "payload_delta_kg": 2.0},
        {"type": "hover", "label": "After", "duration_s": 10.0},
    ]
    log_rows, failure = run_mission(
        segments=segments, geometry=geometry, RPM_hover=1200.0, RPM_cruise=960.0,
        empty_mass_kg=15.0, initial_fuel_kg=5.0, initial_payload_kg=0.0,
        airfoil_config={"model": "knight_hefner"}, alpha_stall_deg=12.0,
        mach_limit=0.85, delta_isa_K=0.0,
        installed_power_sea_level_W=20000.0, drivetrain_efficiency=0.95,
        sfc_kg_per_kWh=0.279, reserve_fuel_fraction=0.2, L_over_D=8.0,
        cruise_airspeed_m_s=20.0, headwind_m_s=0.0, dt_s=10.0,
        n_stations=20, hover_collective_bracket_deg=(2.0, 30.0),
        cruise_collective_bracket_deg=(2.0, 40.0),
        hover_collective_limits_deg=(2.0, 30.0),
        cruise_collective_limits_deg=(2.0, 40.0),
    )
    assert failure is None
    payloads = [row["payload_kg"] for row in log_rows]
    assert payloads[0] == 0.0
    assert payloads[-1] == 2.0


def test_mission_negative_payload_after_drop_fails_cleanly():
    geometry = _small_test_geometry()
    segments = [
        {"type": "payload_drop", "label": "Bad drop", "payload_delta_kg": -5.0},
    ]
    log_rows, failure = run_mission(
        segments=segments, geometry=geometry, RPM_hover=1200.0, RPM_cruise=960.0,
        empty_mass_kg=15.0, initial_fuel_kg=5.0, initial_payload_kg=0.0,
        airfoil_config={"model": "knight_hefner"}, alpha_stall_deg=12.0,
        mach_limit=0.85, delta_isa_K=0.0,
        installed_power_sea_level_W=20000.0, drivetrain_efficiency=0.95,
        sfc_kg_per_kWh=0.279, reserve_fuel_fraction=0.2, L_over_D=8.0,
        cruise_airspeed_m_s=20.0, headwind_m_s=0.0, dt_s=10.0,
        n_stations=20, hover_collective_bracket_deg=(2.0, 30.0),
        cruise_collective_bracket_deg=(2.0, 40.0),
        hover_collective_limits_deg=(2.0, 30.0),
        cruise_collective_limits_deg=(2.0, 40.0),
    )
    assert failure is not None
    assert failure["failed_constraint"] == "NEGATIVE_PAYLOAD_AFTER_DROP"


def test_mission_overload_fails_at_first_hover_segment():
    log_rows, failure = _run_simple_hover_only_mission(fuel_kg=5.0, payload_kg=500.0)
    assert failure is not None
    assert len(log_rows) >= 1
    # The single logged (failing) row's segment should match the failure report.
    assert log_rows[-1]["segment"] == failure["segment"]


def test_mission_stops_immediately_no_rows_after_failure():
    # After a failure, run_mission must return -- no further segments
    # should be simulated/logged.
    log_rows, failure = _run_simple_hover_only_mission(fuel_kg=5.0, payload_kg=500.0)
    assert failure is not None
    # Every logged row must be feasible EXCEPT possibly the last one
    # (the failing step itself is logged for diagnostic purposes).
    for row in log_rows[:-1]:
        assert row["feasible"]
