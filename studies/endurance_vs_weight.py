"""
endurance_vs_weight.py

Brief Section 7.3: "Plot hover endurance against takeoff weight,
including the adopted reserve-fuel requirement."

For a range of takeoff weights (varying fuel load at fixed payload),
computes hover fuel-burn rate at that INITIAL weight (a standard
simplification for this kind of preliminary chart -- fuel burn actually
decreases slightly as the aircraft gets lighter through the hover, so
this slightly underestimates true endurance) and divides the USABLE
fuel (total fuel minus the configured reserve fraction) by that rate.

Run with:  python studies/endurance_vs_weight.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from studies.fuel_burn_vs_weight import (
    load_configs, build_geometry, trim_collective_for_thrust, G,
)
from src.atmosphere import isa_atmosphere
from src.bemt import solve_rotor_axial_flow
from src.propulsion import power_available_W_v2, fuel_flow_kg_s_v2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
N_WEIGHT_POINTS = 12


def main():
    aircraft_cfg, derived, mission_cfg = load_configs()
    geometry = build_geometry(derived)
    RPM_hover = derived["rpm_schedule"]["hover_rpm"]
    Omega = RPM_hover * 2 * np.pi / 60.0
    airfoil_config = aircraft_cfg["airfoil"]
    n_stations = aircraft_cfg["numerics"]["n_stations"]
    atmosphere = isa_atmosphere(aircraft_cfg["atmosphere"]["altitude_m"],
                                aircraft_cfg["atmosphere"]["delta_isa_K"])
    installed_power = derived["power_estimate"]["installed_power_estimate_W"]
    drivetrain_eff = aircraft_cfg["power_and_drivetrain"]["drivetrain_efficiency"]
    sfc_rated = mission_cfg["propulsion"]["sfc_kg_per_kWh"]
    reserve_fraction = mission_cfg["reserve_policy"]["reserve_fuel_fraction"]

    mb = derived["mass_breakdown"]
    empty_mass = mb["empty_mass_kg"]
    payload_mass = mb["payload_kg"]
    max_fuel = mb["fuel_mass_kg"]

    fuel_loads = np.linspace(0.10 * max_fuel, max_fuel, N_WEIGHT_POINTS)
    takeoff_weights_kg = empty_mass + payload_mass + fuel_loads

    endurance_min = []
    feasible = []

    for fuel_kg, W_kg in zip(fuel_loads, takeoff_weights_kg):
        T_target_per_rotor = W_kg * G / 2.0
        trim_deg = trim_collective_for_thrust(
            geometry, atmosphere, Omega, T_target_per_rotor, airfoil_config, n_stations)
        if trim_deg is None:
            endurance_min.append(np.nan)
            feasible.append(False)
            continue
        result = solve_rotor_axial_flow(geometry, atmosphere, Omega, np.deg2rad(trim_deg),
                                        airfoil_config, V_axial=0.0, n_stations=n_stations)
        power_required_total_W = 2.0 * result.P / drivetrain_eff
        power_avail_W = power_available_W_v2(atmosphere, installed_power)
        ff_kg_s = fuel_flow_kg_s_v2(power_required_total_W, installed_power, sfc_rated)

        usable_fuel_kg = fuel_kg * (1.0 - reserve_fraction)
        endurance_s = usable_fuel_kg / ff_kg_s if ff_kg_s > 0 else np.nan
        endurance_min.append(endurance_s / 60.0)
        feasible.append(result.all_converged and power_required_total_W <= power_avail_W)

    print("=" * 70)
    print("Brief 7.3: Hover endurance vs. takeoff weight (with reserve fuel)")
    print(f"Reserve fuel policy: {reserve_fraction:.0%} of total fuel load held back")
    print("=" * 70)
    print(f"{'Takeoff wt [kg]':>18s} {'Fuel load [kg]':>16s} {'Endurance [min]':>18s} {'Feasible':>10s}")
    for fuel_kg, W, end, feas in zip(fuel_loads, takeoff_weights_kg, endurance_min, feasible):
        print(f"{W:18.1f} {fuel_kg:16.1f} {end:18.1f} {str(feas):>10s}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(takeoff_weights_kg, endurance_min, "o-", color="tab:purple")
    ax.set_xlabel("Takeoff weight, kg")
    ax.set_ylabel("Hover endurance, min (usable fuel only, reserve excluded)")
    ax.set_title("Hover endurance vs. takeoff weight")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "endurance_vs_weight.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print("-" * 70)
    print("OBSERVED TREND: heavier takeoff weight means both MORE fuel loaded")
    print("(more endurance, all else equal) AND higher fuel-burn rate (less")
    print("endurance per kg of fuel) -- these compete. Whichever effect")
    print("dominates over this sweep is visible directly in the plot/table")
    print("above; do not assume a monotonic direction without checking.")
    print(f"Plot written: {path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
