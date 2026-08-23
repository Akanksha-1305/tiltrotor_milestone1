"""
mission.py

Mission Planner v1: a segment-based, time-stepping simulator that
tracks aircraft mass, fuel, altitude, and rotor operating point through
a sequence of flight segments, calling the BEMT solver (src.bemt) as
its aerodynamic backend at every timestep -- it never duplicates rotor
physics itself.

Supported segment types (brief Section 13):
    hover, climb, descent, cruise, loiter, payload_pickup, payload_drop

At each timestep the planner:
    1. Determines the required thrust for the current flight condition
       (quasi-steady: hover/climb/descent/loiter require thrust = current
       weight; cruise requires thrust = weight / L_over_D, a PROJECT
       ASSUMPTION substitute for a real fuselage drag polar -- see
       config/mission.yaml).
    2. Root-finds the trim collective via the SAME BEMT solver used
       throughout this project (src.bemt.solve_rotor_axial_flow).
    3. Checks feasibility: BEMT convergence, trim found at all, stall/
       Mach limits (src.limits), collective within the allowed
       operational range, power required vs. power available
       (src.propulsion), and fuel/reserve-fuel availability.
    4. If feasible, burns fuel for this timestep (src.propulsion),
       updates mass/altitude/time, and logs the step.
    5. If NOT feasible, logs the failing step with the specific reason
       and STOPS the mission immediately (brief Section 14: "stop at
       the first failure and explain why").

Quasi-steady assumption: climb/descent/cruise segments are treated as
constant-rate, unaccelerated flight (thrust = weight in vertical
segments, thrust = weight/(L/D) in cruise) -- transient
acceleration/deceleration phases are NOT modeled. This is a standard
simplification for a Milestone 1 mission planner and is documented here
explicitly rather than silently assumed.

NOTE ON DESCENT (IMPORTANT): a diagnostic scan performed while building
this planner found that solve_rotor_axial_flow's trim search for
NEGATIVE V_axial (true vertical descent) only succeeds SPORADICALLY --
a handful of isolated descent rates converge while most nearby rates in
the same band do not, rather than a smooth, continuous feasible region.
This confirms the actuator-disk momentum theory used by the BEMT
solver is NOT reliably solvable in the vortex-ring-state/descent
regime (already flagged as a documented limitation in src/bemt.py's
module docstring) -- it is not merely "harder to trim," it is
genuinely ill-posed there for this simple momentum-theory model.

Rather than present unreliable numbers from a handful of lucky
brentq brackets as if they were validated descent performance, this
planner uses an explicit, documented SIMPLIFICATION for descent
segments: the required thrust is trimmed at V_axial=0 (i.e. descent
power is approximated as equal to a HOVER trim at the same gross mass/
altitude), while altitude is still decremented at the segment's real
descent rate for kinematic/timing purposes. This decouples the
(unreliable) aerodynamic descent power estimate from the (straightforward)
altitude bookkeeping. A real design would replace this with validated
descent/autorotation performance data or a more sophisticated inflow
model (e.g. a generalized/empirical descent inflow correction) --
DATA REQUIRED / future work, not implemented here.
"""

import numpy as np
from scipy.optimize import brentq

from src.bemt import solve_rotor_axial_flow
from src.limits import evaluate_limits
from src.propulsion import (
    power_available_W, fuel_flow_kg_s,
    power_available_W_v2, fuel_flow_kg_s_v2, DEFAULT_CRITICAL_ALTITUDE_M,
)
from src.drag import parasite_drag_N, FLAT_PLATE_AREA_M2

G = 9.80665

FAILURE_PRIORITY = [
    "BEMT_TRIM_NOT_FOUND",
    "BEMT_NOT_CONVERGED",
    "COLLECTIVE_OUT_OF_ALLOWED_RANGE",
    "STALL_LIMIT_EXCEEDED",
    "TIP_MACH_LIMIT_EXCEEDED",
    "POWER_LIMIT_EXCEEDED",
    "FUEL_EXHAUSTED",
    "RESERVE_FUEL_VIOLATED",
]


class MissionState:
    """Mutable mission state, updated in place as the simulation proceeds."""

    def __init__(self, t_s, altitude_m, fuel_mass_kg, payload_kg, empty_mass_kg):
        self.t_s = t_s
        self.altitude_m = altitude_m
        self.fuel_mass_kg = fuel_mass_kg
        self.payload_kg = payload_kg
        self.empty_mass_kg = empty_mass_kg

    @property
    def gross_mass_kg(self):
        return self.empty_mass_kg + self.payload_kg + self.fuel_mass_kg


def _atmosphere_at(altitude_m, delta_isa_K):
    from src.atmosphere import isa_atmosphere
    return isa_atmosphere(altitude_m, delta_isa_K)


def _find_trim_collective(geometry, atmosphere, Omega, V_axial, T_target,
                          airfoil_config, n_stations, bracket_deg):
    """Root-find the collective (deg) giving BEMT thrust = T_target at
    this V_axial/altitude/RPM. Returns None if no sign change is found
    in the bracket (thrust unachievable there)."""
    def residual(c_deg):
        result = solve_rotor_axial_flow(
            geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
            collective_rad=np.deg2rad(c_deg), airfoil_config=airfoil_config,
            V_axial=V_axial, n_stations=n_stations,
        )
        return result.T - T_target

    lo, hi = bracket_deg
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        return None
    return brentq(residual, lo, hi, xtol=1e-6)


def _step_condition(segment_type, cruise_airspeed_m_s, climb_rate_m_s):
    """Return (V_axial, is_cruise) for the given segment type.

    NOTE: "descent" deliberately returns V_axial=0.0 (hover-equivalent
    thrust trim), NOT -climb_rate_m_s -- see the module docstring's
    "NOTE ON DESCENT" for why the true negative-V_axial BEMT trim is not
    used here. Altitude is still decremented at the real descent rate
    by the caller; only the aerodynamic power estimate is simplified.
    """
    if segment_type in ("hover", "loiter"):
        return 0.0, False
    elif segment_type == "climb":
        return climb_rate_m_s, False
    elif segment_type == "descent":
        return 0.0, False  # see NOTE ON DESCENT above
    elif segment_type == "cruise":
        return cruise_airspeed_m_s, True
    else:
        raise ValueError(f"Unsupported flight segment_type: {segment_type}")


def run_mission(segments, geometry, RPM_hover, RPM_cruise, empty_mass_kg,
                initial_fuel_kg, initial_payload_kg, airfoil_config,
                alpha_stall_deg, mach_limit, delta_isa_K,
                installed_power_sea_level_W, drivetrain_efficiency,
                sfc_kg_per_kWh, reserve_fuel_fraction, L_over_D,
                cruise_airspeed_m_s, headwind_m_s, dt_s, n_stations,
                hover_collective_bracket_deg, cruise_collective_bracket_deg,
                hover_collective_limits_deg, cruise_collective_limits_deg,
                drag_model="flat_plate", flat_plate_area_m2=FLAT_PLATE_AREA_M2,
                use_v2_propulsion=True, critical_altitude_m=DEFAULT_CRITICAL_ALTITUDE_M):
    """
    Run a mission defined by a list of segment dicts. Returns
    (log_rows, failure) where log_rows is a list of per-step dicts and
    failure is None (mission completed) or a dict describing the first
    violated constraint (brief Section 14 reporting fields).

    Each segment dict has keys:
        type: "hover"|"climb"|"descent"|"cruise"|"loiter"|
              "payload_pickup"|"payload_drop"
        label: str, human-readable description
        duration_s: float (all types except cruise, which may instead
                    give range_km)
        climb_rate_m_s: float, required for climb/descent
        range_km: float, alternative to duration_s for cruise
        payload_delta_kg: float, required for payload_pickup/payload_drop
                    (positive for pickup, negative for drop -- sign is
                    used as given, not inferred from type)
        altitude_m: float, optional -- if given, RESETS the mission's
                    current altitude at the start of this segment
                    (used e.g. for the very first ground/takeoff segment)

    Phase 8 additions (all optional, with Phase-8-realistic defaults):
        drag_model: "flat_plate" (default, src.drag's cited UH-60-based
                    equivalent flat-plate area) or "L_over_D" (Phase 7
                    legacy, T_cruise = Weight / L_over_D).
        flat_plate_area_m2: only used if drag_model="flat_plate".
        use_v2_propulsion: if True (default), uses the Phase 8 flat-rated
                    power-available model and partial-power-corrected
                    SFC (src.propulsion's *_v2 functions). If False,
                    uses the Phase 7 simple linear-density-lapse /
                    constant-SFC models, for comparison.
        critical_altitude_m: only used if use_v2_propulsion=True.
    """
    Omega_hover = RPM_hover * 2 * np.pi / 60.0
    Omega_cruise = RPM_cruise * 2 * np.pi / 60.0

    total_fuel_kg = initial_fuel_kg
    reserve_fuel_kg = reserve_fuel_fraction * total_fuel_kg

    state = MissionState(t_s=0.0, altitude_m=0.0, fuel_mass_kg=initial_fuel_kg,
                         payload_kg=initial_payload_kg, empty_mass_kg=empty_mass_kg)

    log_rows = []
    failure = None

    def log_row(segment_label, segment_type, collective_deg, T_per_rotor_N,
               P_per_rotor_W, power_required_total_W, power_avail_W,
               fuel_flow, feasible, failed_constraint):
        power_margin_W = power_avail_W - power_required_total_W if power_avail_W is not None else None
        row = {
            "t_s": state.t_s, "segment": segment_label, "segment_type": segment_type,
            "altitude_m": state.altitude_m, "gross_mass_kg": state.gross_mass_kg,
            "fuel_mass_kg": state.fuel_mass_kg, "payload_kg": state.payload_kg,
            "collective_deg": collective_deg, "T_per_rotor_N": T_per_rotor_N,
            "P_per_rotor_W": P_per_rotor_W, "power_required_total_W": power_required_total_W,
            "power_available_W": power_avail_W, "power_margin_W": power_margin_W,
            "fuel_flow_kg_s": fuel_flow, "feasible": feasible,
            "failed_constraint": failed_constraint,
        }
        log_rows.append(row)
        return row

    for segment in segments:
        seg_type = segment["type"]
        seg_label = segment.get("label", seg_type)

        if "altitude_m" in segment:
            state.altitude_m = segment["altitude_m"]

        if seg_type in ("payload_pickup", "payload_drop"):
            state.payload_kg += segment["payload_delta_kg"]
            log_row(seg_label, seg_type, None, None, None, None, None, 0.0, True, None)
            if state.payload_kg < 0:
                failure = {
                    "segment": seg_label, "t_s": state.t_s, "altitude_m": state.altitude_m,
                    "gross_mass_kg": state.gross_mass_kg, "power_required_W": None,
                    "power_available_W": None, "margin_W": None,
                    "failed_constraint": "NEGATIVE_PAYLOAD_AFTER_DROP",
                }
                return log_rows, failure
            continue

        V_axial, is_cruise = _step_condition(
            seg_type, cruise_airspeed_m_s, segment.get("climb_rate_m_s"))

        if is_cruise:
            Omega = Omega_cruise
            bracket = cruise_collective_bracket_deg
            allowed_range = cruise_collective_limits_deg
            ground_speed = cruise_airspeed_m_s - headwind_m_s
            if ground_speed <= 0:
                failure = {
                    "segment": seg_label, "t_s": state.t_s, "altitude_m": state.altitude_m,
                    "gross_mass_kg": state.gross_mass_kg, "power_required_W": None,
                    "power_available_W": None, "margin_W": None,
                    "failed_constraint": "HEADWIND_EXCEEDS_AIRSPEED",
                }
                return log_rows, failure
            if "range_km" in segment:
                duration_s = segment["range_km"] * 1000.0 / ground_speed
            else:
                duration_s = segment["duration_s"]
        else:
            Omega = Omega_hover
            bracket = hover_collective_bracket_deg
            allowed_range = hover_collective_limits_deg
            duration_s = segment["duration_s"]

        climb_rate = segment.get("climb_rate_m_s", 0.0)
        elapsed = 0.0
        while elapsed < duration_s - 1e-9:
            step_dt = min(dt_s, duration_s - elapsed)

            atmosphere = _atmosphere_at(state.altitude_m, delta_isa_K)

            if seg_type == "cruise":
                if drag_model == "flat_plate":
                    T_target_total = parasite_drag_N(
                        abs(V_axial), atmosphere.rho, flat_plate_area_m2)
                elif drag_model == "L_over_D":
                    T_target_total = state.gross_mass_kg * G / L_over_D
                else:
                    raise ValueError(f"Unknown drag_model: {drag_model}")
            else:
                T_target_total = state.gross_mass_kg * G
            T_target_per_rotor = T_target_total / 2.0

            trim_deg = _find_trim_collective(
                geometry, atmosphere, Omega, V_axial, T_target_per_rotor,
                airfoil_config, n_stations, bracket,
            )

            if trim_deg is None:
                failure = {
                    "segment": seg_label, "t_s": state.t_s, "altitude_m": state.altitude_m,
                    "gross_mass_kg": state.gross_mass_kg, "power_required_W": None,
                    "power_available_W": None, "margin_W": None,
                    "failed_constraint": "BEMT_TRIM_NOT_FOUND",
                }
                log_row(seg_label, seg_type, None, T_target_per_rotor, None,
                       None, None, None, False, "BEMT_TRIM_NOT_FOUND")
                return log_rows, failure

            result = solve_rotor_axial_flow(
                geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
                collective_rad=np.deg2rad(trim_deg), airfoil_config=airfoil_config,
                V_axial=V_axial, n_stations=n_stations,
            )
            limits_report = evaluate_limits(result, alpha_stall_deg=alpha_stall_deg,
                                            mach_limit=mach_limit)

            power_required_total_W = 2.0 * result.P / drivetrain_efficiency
            if use_v2_propulsion:
                power_avail_W = power_available_W_v2(
                    atmosphere, installed_power_sea_level_W, critical_altitude_m)
                ff = fuel_flow_kg_s_v2(
                    power_required_total_W, installed_power_sea_level_W, sfc_kg_per_kWh)
            else:
                power_avail_W = power_available_W(atmosphere, installed_power_sea_level_W)
                ff = fuel_flow_kg_s(power_required_total_W, sfc_kg_per_kWh)
            fuel_burned = ff * step_dt
            fuel_after = state.fuel_mass_kg - fuel_burned

            failed_constraint = None
            if not result.all_converged:
                failed_constraint = "BEMT_NOT_CONVERGED"
            elif not (allowed_range[0] <= trim_deg <= allowed_range[1]):
                failed_constraint = "COLLECTIVE_OUT_OF_ALLOWED_RANGE"
            elif limits_report.stall_report.any_stalled:
                failed_constraint = "STALL_LIMIT_EXCEEDED"
            elif limits_report.mach_report.limit_exceeded:
                failed_constraint = "TIP_MACH_LIMIT_EXCEEDED"
            elif power_required_total_W > power_avail_W:
                failed_constraint = "POWER_LIMIT_EXCEEDED"
            elif fuel_after < 0:
                failed_constraint = "FUEL_EXHAUSTED"
            elif fuel_after < reserve_fuel_kg:
                failed_constraint = "RESERVE_FUEL_VIOLATED"

            feasible = failed_constraint is None
            row = log_row(seg_label, seg_type, trim_deg, result.T, result.P,
                         power_required_total_W, power_avail_W, ff, feasible,
                         failed_constraint)

            if not feasible:
                failure = {
                    "segment": seg_label, "t_s": state.t_s, "altitude_m": state.altitude_m,
                    "gross_mass_kg": state.gross_mass_kg,
                    "power_required_W": power_required_total_W,
                    "power_available_W": power_avail_W,
                    "margin_W": power_avail_W - power_required_total_W,
                    "failed_constraint": failed_constraint,
                }
                return log_rows, failure

            # Commit the step.
            state.fuel_mass_kg = fuel_after
            state.t_s += step_dt
            if seg_type == "climb":
                state.altitude_m += climb_rate * step_dt
            elif seg_type == "descent":
                state.altitude_m -= climb_rate * step_dt
            elapsed += step_dt

    return log_rows, failure
