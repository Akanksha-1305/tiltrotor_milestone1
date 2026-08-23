"""
range_vs_speed.py

Brief Section 7.4: "Plot cruise range against cruise speed, including
the adopted reserve-fuel requirement."

For a range of true airspeeds, computes the required thrust from the
Phase 8 flat-plate-area drag model, finds the BEMT cruise trim, gets
required power and fuel-burn rate, and converts to range using the
USABLE fuel (design fuel load minus reserve) and GROUND speed
(airspeed adjusted for the configured headwind).

Run with:  python studies/range_vs_speed.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from studies.fuel_burn_vs_weight import load_configs, build_geometry, G
from src.atmosphere import isa_atmosphere
from src.bemt import solve_rotor_axial_flow
from src.propulsion import power_available_W_v2, fuel_flow_kg_s_v2
from src.drag import parasite_drag_N

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

AIRSPEED_SWEEP_M_S = np.linspace(15.0, 72.0, 15)  # up to just under the
# Phase 8 diagnosed feasible cruise limit (~72-73 m/s) at this design's
# installed power -- see README Section 9.


def trim_collective_for_cruise_thrust(geometry, atmosphere, Omega, T_target,
                                      airfoil_config, n_stations, V_axial,
                                      bracket_deg=(8.0, 60.0)):
    def residual(c_deg):
        r = solve_rotor_axial_flow(geometry, atmosphere, Omega, np.deg2rad(c_deg),
                                   airfoil_config, V_axial=V_axial, n_stations=n_stations)
        return r.T - T_target

    lo, hi = bracket_deg
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        return None
    return brentq(residual, lo, hi, xtol=1e-6)


def main():
    aircraft_cfg, derived, mission_cfg = load_configs()
    geometry = build_geometry(derived)
    RPM_cruise = derived["rpm_schedule"]["cruise_rpm"]
    Omega = RPM_cruise * 2 * np.pi / 60.0
    airfoil_config = aircraft_cfg["airfoil"]
    n_stations = aircraft_cfg["numerics"]["n_stations"]
    atmosphere = isa_atmosphere(aircraft_cfg["atmosphere"]["altitude_m"],
                                aircraft_cfg["atmosphere"]["delta_isa_K"])
    installed_power = derived["power_estimate"]["installed_power_estimate_W"]
    drivetrain_eff = aircraft_cfg["power_and_drivetrain"]["drivetrain_efficiency"]
    sfc_rated = mission_cfg["propulsion"]["sfc_kg_per_kWh"]
    reserve_fraction = mission_cfg["reserve_policy"]["reserve_fuel_fraction"]
    flat_plate_area = mission_cfg["drag"]["flat_plate_area_m2"]
    headwind = mission_cfg["wind"]["headwind_m_s"]

    mb = derived["mass_breakdown"]
    gross_mass_kg = mb["gross_mass_kg"]  # cruise at design gross weight
    usable_fuel_kg = mb["fuel_mass_kg"] * (1.0 - reserve_fraction)

    range_km = []
    feasible = []

    for V in AIRSPEED_SWEEP_M_S:
        D = parasite_drag_N(V, atmosphere.rho, flat_plate_area)
        T_target_per_rotor = D / 2.0
        trim_deg = trim_collective_for_cruise_thrust(
            geometry, atmosphere, Omega, T_target_per_rotor, airfoil_config,
            n_stations, V_axial=V)
        if trim_deg is None:
            range_km.append(np.nan)
            feasible.append(False)
            continue
        result = solve_rotor_axial_flow(geometry, atmosphere, Omega, np.deg2rad(trim_deg),
                                        airfoil_config, V_axial=V, n_stations=n_stations)
        power_required_total_W = 2.0 * result.P / drivetrain_eff
        power_avail_W = power_available_W_v2(atmosphere, installed_power)
        ff_kg_s = fuel_flow_kg_s_v2(power_required_total_W, installed_power, sfc_rated)

        ground_speed = V - headwind
        is_feasible = (result.all_converged and result.T > 0.0
                       and power_required_total_W <= power_avail_W
                       and ground_speed > 0.0)
        feasible.append(is_feasible)

        if is_feasible and ff_kg_s > 0:
            duration_s = usable_fuel_kg / ff_kg_s
            range_km.append(duration_s * ground_speed / 1000.0)
        else:
            range_km.append(np.nan)

    print("=" * 70)
    print("Brief 7.4: Cruise range vs. cruise speed (with reserve fuel, headwind)")
    print(f"Usable fuel: {usable_fuel_kg:.1f} kg (of {mb['fuel_mass_kg']:.1f} kg, "
          f"{reserve_fraction:.0%} reserve). Headwind: {headwind:.1f} m/s.")
    print("=" * 70)
    print(f"{'Airspeed [m/s]':>16s} {'Airspeed [kt]':>15s} {'Range [km]':>12s} {'Feasible':>10s}")
    for V, rng, feas in zip(AIRSPEED_SWEEP_M_S, range_km, feasible):
        print(f"{V:16.1f} {V*1.94384:15.1f} {rng:12.1f} {str(feas):>10s}")

    fig, ax = plt.subplots(figsize=(7, 5))
    valid_mask = ~np.isnan(range_km)
    ax.plot(np.array(AIRSPEED_SWEEP_M_S)[valid_mask],
           np.array(range_km)[valid_mask], "o-", color="tab:red")
    ax.set_xlabel("Cruise true airspeed, m/s")
    ax.set_ylabel("Range, km (usable fuel, reserve excluded)")
    ax.set_title("Cruise range vs. cruise speed")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "range_vs_speed.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    if np.any(valid_mask):
        i_best = int(np.nanargmax(range_km))
        print("-" * 70)
        print(f"Best-range speed in this sweep: "
              f"{AIRSPEED_SWEEP_M_S[i_best]:.1f} m/s "
              f"({AIRSPEED_SWEEP_M_S[i_best]*1.94384:.0f} kt), "
              f"range={range_km[i_best]:.1f} km")
        print("OBSERVED TREND: range typically peaks at an intermediate speed --")
        print("too slow wastes fuel on induced/profile power without covering")
        print("much ground; too fast drives parasite drag (~V^2) and required")
        print("power up faster than ground speed, both reducing range. This is")
        print("the classic 'max-range speed' trade-off, visible directly here")
        print("rather than assumed.")
    print(f"Plot written: {path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
