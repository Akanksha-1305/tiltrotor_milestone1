"""
example_mission.py

Phase 7 demonstration cases (brief "Demonstration Cases" / Mission test):
    1. A feasible MEDEVAC round-trip mission: takeoff hover, climb,
       cruise to an incident site, descend, hover, pick up a patient,
       hover, climb, cruise back, descend, land hover.
    2. A DELIBERATELY INFEASIBLE mission (excessive payload), showing
       the mission planner stops at the first violated constraint and
       reports it clearly.

Run with:  python missions/example_mission.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.geometry import RotorGeometry
from src.mission import run_mission

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIRCRAFT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft.yaml")
DERIVED_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft_derived.yaml")
MISSION_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "mission.yaml")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "plots")  # CSV logs alongside plots


def load_configs():
    if not os.path.exists(DERIVED_PATH):
        raise FileNotFoundError(
            f"{DERIVED_PATH} not found -- run studies/rotor_design.py first."
        )
    with open(AIRCRAFT_CONFIG_PATH) as f:
        aircraft_cfg = yaml.safe_load(f)
    with open(DERIVED_PATH) as f:
        derived = yaml.safe_load(f)
    with open(MISSION_CONFIG_PATH) as f:
        mission_cfg = yaml.safe_load(f)
    return aircraft_cfg, derived, mission_cfg


def build_geometry(derived):
    g = derived["rotor_geometry"]
    return RotorGeometry(
        R=g["R_m"], root_cutout=g["root_cutout_m"], B=g["B"],
        root_chord=g["root_chord_m"], tip_chord=g["tip_chord_m"],
        twist_root_deg=g["twist_root_deg"], twist_tip_deg=g["twist_tip_deg"],
    )


def feasible_mission_segments(payload_pickup_kg, climb_descent_rate_m_s=4.0):
    """A round-trip MEDEVAC mission: base -> incident site -> base.

    climb_descent_rate_m_s default of 4.0 (not 5.0) was chosen after
    diagnosing that 5.0 m/s climb leaves essentially zero installed-
    power margin at this design's gross weight (fails by <0.1%,
    POWER_LIMIT_EXCEEDED) -- see README Section 9/10 for the full
    diagnosis. 4.0 m/s is comfortably feasible and still a normal
    climb rate.
    """
    climb_descent_duration_s = 500.0 / climb_descent_rate_m_s
    return [
        {"type": "hover", "label": "Takeoff hover (base)", "duration_s": 60.0,
         "altitude_m": 0.0},
        {"type": "climb", "label": "Climb to cruise altitude",
         "climb_rate_m_s": climb_descent_rate_m_s, "duration_s": climb_descent_duration_s},
        {"type": "cruise", "label": "Cruise to incident site", "range_km": 80.0},
        {"type": "descent", "label": "Descend to site", "climb_rate_m_s": climb_descent_rate_m_s,
         "duration_s": climb_descent_duration_s},
        {"type": "hover", "label": "Hover/land at site", "duration_s": 60.0},
        {"type": "payload_pickup", "label": "Pick up patient",
         "payload_delta_kg": payload_pickup_kg},
        {"type": "hover", "label": "Takeoff hover (site)", "duration_s": 60.0},
        {"type": "climb", "label": "Climb to cruise altitude (return)",
         "climb_rate_m_s": climb_descent_rate_m_s, "duration_s": climb_descent_duration_s},
        {"type": "cruise", "label": "Cruise back to base", "range_km": 80.0},
        {"type": "descent", "label": "Descend to base", "climb_rate_m_s": climb_descent_rate_m_s,
         "duration_s": climb_descent_duration_s},
        {"type": "hover", "label": "Landing hover (base)", "duration_s": 60.0},
    ]


def run_and_report(name, segments, geometry, aircraft_cfg, derived, mission_cfg,
                   initial_payload_kg, initial_fuel_kg):
    n = mission_cfg["numerics"]
    log_rows, failure = run_mission(
        segments=segments, geometry=geometry,
        RPM_hover=derived["rpm_schedule"]["hover_rpm"],
        RPM_cruise=derived["rpm_schedule"]["cruise_rpm"],
        empty_mass_kg=derived["mass_breakdown"]["empty_mass_kg"],
        initial_fuel_kg=initial_fuel_kg, initial_payload_kg=initial_payload_kg,
        airfoil_config=aircraft_cfg["airfoil"],
        alpha_stall_deg=aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
        mach_limit=aircraft_cfg["mach_limit"]["mach_max"],
        delta_isa_K=aircraft_cfg["atmosphere"]["delta_isa_K"],
        installed_power_sea_level_W=derived["power_estimate"]["installed_power_estimate_W"],
        drivetrain_efficiency=aircraft_cfg["power_and_drivetrain"]["drivetrain_efficiency"],
        sfc_kg_per_kWh=mission_cfg["propulsion"]["sfc_kg_per_kWh"],
        reserve_fuel_fraction=mission_cfg["reserve_policy"]["reserve_fuel_fraction"],
        L_over_D=mission_cfg["cruise_assumptions"]["L_over_D"],
        cruise_airspeed_m_s=mission_cfg["cruise_assumptions"]["true_airspeed_m_s"],
        headwind_m_s=mission_cfg["wind"]["headwind_m_s"],
        dt_s=n["dt_s"], n_stations=n["n_stations"],
        hover_collective_bracket_deg=tuple(n["hover_collective_bracket_deg"]),
        cruise_collective_bracket_deg=tuple(n["cruise_collective_bracket_deg"]),
        hover_collective_limits_deg=tuple(mission_cfg["collective_limits"]["hover_deg_range"]),
        cruise_collective_limits_deg=tuple(mission_cfg["collective_limits"]["cruise_deg_range"]),
        drag_model="flat_plate",
        flat_plate_area_m2=mission_cfg["drag"]["flat_plate_area_m2"],
        use_v2_propulsion=True,
        critical_altitude_m=mission_cfg["propulsion"]["critical_altitude_m"],
    )

    print("=" * 70)
    print(f"MISSION: {name}")
    print("=" * 70)
    df = pd.DataFrame(log_rows)
    if len(df) > 0:
        print(f"Steps logged: {len(df)}")
        print(f"Final time: {df['t_s'].iloc[-1]/60:.1f} min")
        print(f"Final fuel remaining: {df['fuel_mass_kg'].iloc[-1]:.1f} kg "
              f"(started with {initial_fuel_kg:.1f} kg)")
        print(f"Final gross mass: {df['gross_mass_kg'].iloc[-1]:.1f} kg")

    if failure is None:
        print("\nMISSION COMPLETE -- all segments feasible.")
    else:
        print("\n*** MISSION FAILED ***")
        print(f"  SEGMENT           : {failure['segment']}")
        print(f"  TIME               : {failure['t_s']/60:.2f} min")
        print(f"  ALTITUDE           : {failure['altitude_m']:.1f} m")
        print(f"  GROSS WEIGHT       : {failure['gross_mass_kg']:.1f} kg")
        if failure['power_required_W'] is not None:
            print(f"  POWER REQUIRED     : {failure['power_required_W']/1000:.1f} kW")
            print(f"  POWER AVAILABLE    : {failure['power_available_W']/1000:.1f} kW")
            print(f"  MARGIN             : {failure['margin_W']/1000:.1f} kW")
        print(f"  FAILED CONSTRAINT  : {failure['failed_constraint']}")

    csv_path = os.path.join(OUTPUTS_DIR, f"mission_log_{name.replace(' ', '_').lower()}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nLog written: {csv_path}")

    return df, failure


def make_plot(df, name, plots_dir=PLOTS_DIR):
    os.makedirs(plots_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    t_min = df["t_s"] / 60.0

    ax = axes[0, 0]
    ax.plot(t_min, df["altitude_m"], color="tab:blue")
    ax.set_xlabel("Time, min"); ax.set_ylabel("Altitude, m")
    ax.set_title("Altitude profile"); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_min, df["gross_mass_kg"], color="tab:orange")
    ax.set_xlabel("Time, min"); ax.set_ylabel("Gross mass, kg")
    ax.set_title("Gross mass"); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t_min, df["fuel_mass_kg"], color="tab:green")
    ax.set_xlabel("Time, min"); ax.set_ylabel("Fuel remaining, kg")
    ax.set_title("Fuel remaining"); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    power_req = df["power_required_total_W"].astype(float) / 1000.0
    power_avail = df["power_available_W"].astype(float) / 1000.0
    ax.plot(t_min, power_req, label="Power required", color="tab:red")
    ax.plot(t_min, power_avail, label="Power available", color="tab:gray", linestyle="--")
    ax.set_xlabel("Time, min"); ax.set_ylabel("Power, kW")
    ax.set_title("Power required vs. available"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Phase 7: {name}")
    fig.tight_layout()
    path = os.path.join(plots_dir, f"mission_{name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    aircraft_cfg, derived, mission_cfg = load_configs()
    geometry = build_geometry(derived)

    mb = derived["mass_breakdown"]
    # Base crew + medical equipment already aboard; patient picked up at
    # the incident site (matches Phase 5's payload_kg=450 kg total design
    # allowance: ~300 kg crew+equipment aboard from the start, ~150 kg
    # patient+stretcher picked up mid-mission -- PROJECT ASSUMPTION split).
    initial_payload_kg = 300.0
    patient_pickup_kg = 150.0

    # --- Case 1: feasible mission, full design fuel load ---
    segments_feasible = feasible_mission_segments(patient_pickup_kg)
    df1, failure1 = run_and_report(
        "Feasible MEDEVAC mission", segments_feasible, geometry, aircraft_cfg,
        derived, mission_cfg, initial_payload_kg, mb["fuel_mass_kg"],
    )
    if len(df1) > 0:
        p1 = make_plot(df1, "Feasible MEDEVAC mission")
        print(f"Plot written: {p1}")

    print()

    # --- Case 2: DELIBERATELY INFEASIBLE mission (excessive payload) ---
    # Same profile, but with an unrealistic extra payload added to
    # initial_payload_kg -- deliberately overloads the aircraft so the
    # very first hover segment cannot produce enough thrust within the
    # allowed collective/power limits.
    excessive_extra_kg = 2000.0
    segments_infeasible = feasible_mission_segments(patient_pickup_kg)
    df2, failure2 = run_and_report(
        "Deliberately infeasible mission (overloaded)", segments_infeasible,
        geometry, aircraft_cfg, derived, mission_cfg,
        initial_payload_kg + excessive_extra_kg, mb["fuel_mass_kg"],
    )
    if len(df2) > 0:
        p2 = make_plot(df2, "Deliberately infeasible mission (overloaded)")
        print(f"Plot written: {p2}")

    print("\n" + "=" * 70)
    if failure1 is None and failure2 is not None:
        print("Demonstration cases behaved as intended: mission 1 completed, "
              f"mission 2 failed at '{failure2['failed_constraint']}'.")
    else:
        print("*** Demonstration cases did NOT behave as intended -- check "
              "payload/fuel assumptions above. ***")
    print("=" * 70)


if __name__ == "__main__":
    main()
