"""
rotor_design.py

Phase 5: derive the preliminary tiltrotor rotor design from the
high-level requirements/assumptions in config/aircraft.yaml, verify it
against the BEMT solver (trim collective for hover, stall/Mach/
convergence feasibility), and write the derived rotor design table to
config/aircraft_derived.yaml.

*** config/aircraft_derived.yaml is a GENERATED file -- do not hand-edit
it. Rerun this script to regenerate it (brief Section 19: 
reproducibility: "No important parameter should exist only inside a
function"). ***

Sizing method (each step traceable to one line of physics/definition)
------------------------------------------------------------------------
1. Mass breakdown: empty_mass = empty_mass_fraction * gross_mass;
   fuel_mass = gross_mass - empty_mass - payload (mass closure).
2. Weight: W = gross_mass * g.
3. Disk area from disk loading: A_total = W / DL; twin rotors share the
   weight equally in hover, so A_per_rotor = A_total / 2 and
   R = sqrt(A_per_rotor / pi).
4. Hover RPM from a target tip Mach: Vtip = M_tip_target * a(sea level);
   Omega = Vtip / R; RPM = Omega * 60 / (2*pi).
5. Required blade loading coefficient CT/sigma gives the solidity
   needed to produce T_per_rotor = W/2 at the sized R/Omega:
   CT = T_per_rotor / (rho * A * Vtip^2); sigma = CT / (CT/sigma_target).
6. Solidity -> chord: sigma = B*c_avg/(pi*R), c_avg = (root+tip)/2, with
   tip_chord = root_chord * taper_ratio, solved directly for root_chord.
7. BEMT is then used to find the TRIM collective (root-finder on
   collective, holding everything else fixed) that reproduces
   T_per_rotor exactly -- this is the step that actually exercises and
   validates the sizing against the real solver, not just closed-form
   momentum theory.
8. limits.py checks stall/Mach/convergence at the trim point.
9. Hover power (both rotors, with drivetrain losses and margin) gives a
   preliminary installed-power estimate.

Run with:  python studies/rotor_design.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.optimize import brentq
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover
from src.limits import evaluate_limits

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIRCRAFT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft.yaml")
DERIVED_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft_derived.yaml")

G = 9.80665                 # m/s^2, standard gravity
LB_FT2_TO_N_M2 = 47.880259  # unit conversion factor


def derive_mass_breakdown(cfg):
    mb = cfg["mass_breakdown"]
    gross = mb["gross_mass_kg"]
    empty = mb["empty_mass_fraction"] * gross
    payload = mb["payload_kg"]
    fuel = gross - empty - payload
    if fuel < 0:
        raise ValueError(
            f"Derived fuel mass is negative ({fuel:.1f} kg) -- "
            f"empty_mass_fraction and/or payload_kg in aircraft.yaml "
            f"are inconsistent with gross_mass_kg. Fix the inputs."
        )
    return {"gross_mass_kg": gross, "empty_mass_kg": empty,
            "payload_kg": payload, "fuel_mass_kg": fuel}


def derive_rotor_sizing(cfg, mass_breakdown, atmosphere):
    targets = cfg["rotor_design_targets"]
    W = mass_breakdown["gross_mass_kg"] * G

    DL_N_m2 = targets["disk_loading_lb_ft2"] * LB_FT2_TO_N_M2
    A_total = W / DL_N_m2
    A_per_rotor = A_total / 2.0
    R = np.sqrt(A_per_rotor / np.pi)

    Vtip_hover = targets["tip_mach_hover_target"] * atmosphere.a
    Omega_hover = Vtip_hover / R
    RPM_hover = Omega_hover * 60.0 / (2.0 * np.pi)
    RPM_cruise = RPM_hover * targets["cruise_rpm_fraction"]

    T_per_rotor = W / 2.0
    A = np.pi * R ** 2
    CT_design = T_per_rotor / (atmosphere.rho * A * Vtip_hover ** 2)
    sigma = CT_design / targets["CT_over_sigma_target"]

    B = targets["B"]
    taper_ratio = targets["taper_ratio"]
    root_chord = sigma * np.pi * R / (B * (1.0 + taper_ratio) / 2.0)
    tip_chord = root_chord * taper_ratio

    root_cutout = targets["root_cutout_fraction"] * R

    return {
        "R_m": float(R), "root_cutout_m": float(root_cutout), "B": B,
        "root_chord_m": float(root_chord), "tip_chord_m": float(tip_chord),
        "taper_ratio": taper_ratio, "twist_root_deg": 0.0,
        "twist_tip_deg": targets["twist_tip_deg"],
        "RPM_hover": float(RPM_hover), "RPM_cruise": float(RPM_cruise),
        "disk_loading_N_m2": float(DL_N_m2),
        "T_per_rotor_hover_N": float(T_per_rotor),
        "CT_design": float(CT_design), "sigma_design": float(sigma),
    }


def find_trim_collective(geometry, atmosphere, Omega, T_target,
                          airfoil_config, n_stations,
                          collective_bracket_deg=(2.0, 40.0)):
    """
    Root-find the collective pitch (degrees) that makes the BEMT hover
    thrust equal T_target, using the SAME solver as the rest of the
    project (this is the step that actually validates the closed-form
    sizing above against the real solver).
    """
    def residual(collective_deg):
        result = solve_rotor_hover(
            geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
            collective_rad=np.deg2rad(collective_deg),
            airfoil_config=airfoil_config, n_stations=n_stations,
        )
        return result.T - T_target

    lo, hi = collective_bracket_deg
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        raise RuntimeError(
            f"No sign change in [{lo}, {hi}] deg -- cannot bracket the "
            f"trim collective for T_target={T_target:.1f} N. Residuals: "
            f"{r_lo:.1f} at {lo} deg, {r_hi:.1f} at {hi} deg. Widen the "
            f"bracket or revisit the sizing targets in aircraft.yaml."
        )
    return brentq(residual, lo, hi, xtol=1e-6)


def main():
    with open(AIRCRAFT_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    mass_breakdown = derive_mass_breakdown(cfg)
    atm_cfg = cfg["atmosphere"]
    atmosphere = isa_atmosphere(atm_cfg["altitude_m"], atm_cfg["delta_isa_K"])
    airfoil_config = cfg["airfoil"]
    n_stations = cfg["numerics"]["n_stations"]

    sizing = derive_rotor_sizing(cfg, mass_breakdown, atmosphere)

    geometry = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"],
        twist_tip_deg=sizing["twist_tip_deg"],
    )
    Omega_hover = sizing["RPM_hover"] * 2 * np.pi / 60.0

    trim_collective_deg = find_trim_collective(
        geometry=geometry, atmosphere=atmosphere, Omega=Omega_hover,
        T_target=sizing["T_per_rotor_hover_N"], airfoil_config=airfoil_config,
        n_stations=n_stations,
    )
    trim_result = solve_rotor_hover(
        geometry=geometry, atmosphere_state=atmosphere, Omega=Omega_hover,
        collective_rad=np.deg2rad(trim_collective_deg),
        airfoil_config=airfoil_config, n_stations=n_stations,
    )
    limits_report = evaluate_limits(
        trim_result, alpha_stall_deg=cfg["stall_criterion"]["alpha_stall_deg"],
        mach_limit=cfg["mach_limit"]["mach_max"],
    )

    coll_range = cfg["operating_point"]["collective_deg_range"]
    trim_in_bracket = coll_range["start"] <= trim_collective_deg <= coll_range["stop"]

    pdt = cfg["power_and_drivetrain"]
    hover_shaft_power_per_rotor_W = trim_result.P
    hover_shaft_power_total_W = 2.0 * hover_shaft_power_per_rotor_W
    hover_input_power_total_W = hover_shaft_power_total_W / pdt["drivetrain_efficiency"]
    installed_power_estimate_W = hover_input_power_total_W * pdt["installed_power_margin"]

    # --- Console report -------------------------------------------------
    print("=" * 70)
    print("Phase 5: preliminary tiltrotor aircraft & rotor design")
    print(f"Role: {cfg['mission']['role']}")
    print("=" * 70)
    print("Mass breakdown:")
    for k, v in mass_breakdown.items():
        print(f"  {k:20s} = {v:9.1f} kg")
    print("-" * 70)
    print("Rotor design table (brief Section 5.4):")
    print(f"  Airfoil                = {airfoil_config['model']} "
          f"[NOT a real proprotor airfoil -- see aircraft.yaml note]")
    print(f"  Radius R               = {sizing['R_m']:.3f} m")
    print(f"  RPM schedule           = {sizing['RPM_hover']:.1f} RPM (hover), "
          f"{sizing['RPM_cruise']:.1f} RPM (cruise, "
          f"{cfg['rotor_design_targets']['cruise_rpm_fraction']:.0%} of hover)")
    print(f"  Number of blades B     = {sizing['B']}")
    print(f"  Root chord             = {sizing['root_chord_m']:.4f} m")
    print(f"  Tip chord              = {sizing['tip_chord_m']:.4f} m "
          f"(taper ratio {sizing['taper_ratio']:.2f})")
    print(f"  Twist                  = {sizing['twist_root_deg']:.1f} deg "
          f"(root) to {sizing['twist_tip_deg']:.1f} deg (tip)")
    print(f"  Root cutout            = {sizing['root_cutout_m']:.3f} m")
    print(f"  Collective range       = [{coll_range['start']}, "
          f"{coll_range['stop']}] deg [PLACEHOLDER bracket]")
    print(f"  Solidity sigma         = {sizing['sigma_design']:.4f}")
    print(f"  Disk loading           = {cfg['rotor_design_targets']['disk_loading_lb_ft2']:.1f} "
          f"lb/ft^2 ({sizing['disk_loading_N_m2']:.1f} N/m^2)")
    print("-" * 70)
    print(f"Trim collective for design hover thrust "
          f"({sizing['T_per_rotor_hover_N']:.0f} N/rotor): "
          f"{trim_collective_deg:.2f} deg "
          f"({'inside' if trim_in_bracket else '*** OUTSIDE ***'} the "
          f"configured collective_deg_range bracket)")
    print(trim_result)
    print(limits_report)
    print("-" * 70)
    print("Power estimate (preliminary, NOT a real engine-deck model):")
    print(f"  Hover shaft power, per rotor  = {hover_shaft_power_per_rotor_W/1000:.1f} kW")
    print(f"  Hover shaft power, both rotors = {hover_shaft_power_total_W/1000:.1f} kW")
    print(f"  / drivetrain efficiency ({pdt['drivetrain_efficiency']:.0%}) "
          f"= {hover_input_power_total_W/1000:.1f} kW")
    print(f"  x installed-power margin ({pdt['installed_power_margin']:.2f}) "
          f"= {installed_power_estimate_W/1000:.1f} kW installed [PRELIMINARY]")
    print("=" * 70)

    if not limits_report.feasible:
        print("*** WARNING: design hover point is NOT feasible under the "
              "adopted stall/Mach limits. Revisit aircraft.yaml targets. ***")
    if not trim_in_bracket:
        print("*** WARNING: trim collective falls outside the configured "
              "collective_deg_range -- widen it in aircraft.yaml. ***")

    print()
    print("DISCUSSION NOTE (brief Section 5.5, rotor design rationale):")
    print("  - taper_ratio=0.8 was chosen for conventional structural/tip-")
    print("    stall reasons, NOT because of the Phase 4 taper_study.py trend")
    print("    (that sweep held collective fixed, not thrust, so its 'FM")
    print("    increases with taper ratio' result conflates increased")
    print("    solidity with the taper shape itself and should not be read")
    print("    as 'more taper is always better' -- flagged here explicitly).")
    print("  - twist_tip_deg=-12 deg is a hover-biased compromise; real")
    print("    proprotors typically use much higher built-in twist to serve")
    print("    both hover and high-advance-ratio cruise efficiently, which")
    print("    is outside this Milestone's scope (single hover trim point).")
    print(f"  - FM at the design point ({trim_result.FM:.3f}) is lower than")
    print("    the ~0.78-0.81 typical of real proprotors (per general")
    print("    literature); this reflects the simplistic linear Knight &")
    print("    Hefner airfoil model and untuned twist/taper here, not a")
    print("    fundamentally flawed rotor -- a real design would use a")
    print("    dedicated proprotor airfoil polar and jointly optimize twist")
    print("    for both flight regimes.")

    # --- Write derived (generated) config -------------------------------
    derived = {
        "_GENERATED_BY": "studies/rotor_design.py -- do not hand-edit, rerun the script",
        "mass_breakdown": mass_breakdown,
        "rotor_geometry": {
            "R_m": sizing["R_m"], "root_cutout_m": sizing["root_cutout_m"],
            "B": sizing["B"], "root_chord_m": sizing["root_chord_m"],
            "tip_chord_m": sizing["tip_chord_m"],
            "taper_ratio": sizing["taper_ratio"],
            "twist_root_deg": sizing["twist_root_deg"],
            "twist_tip_deg": sizing["twist_tip_deg"],
            "solidity": sizing["sigma_design"],
        },
        "rpm_schedule": {
            "hover_rpm": sizing["RPM_hover"], "cruise_rpm": sizing["RPM_cruise"],
        },
        "hover_design_point": {
            "trim_collective_deg": float(trim_collective_deg),
            "thrust_per_rotor_N": float(trim_result.T),
            "power_per_rotor_W": float(trim_result.P),
            "CT": float(trim_result.CT), "CP": float(trim_result.CP),
            "FM": float(trim_result.FM),
            "feasible": bool(limits_report.feasible),
            "max_alpha_deg": float(np.rad2deg(limits_report.stall_report.max_alpha_rad)),
            "tip_mach": float(limits_report.mach_report.tip_mach),
        },
        "power_estimate": {
            "hover_shaft_power_total_W": float(hover_shaft_power_total_W),
            "hover_input_power_total_W": float(hover_input_power_total_W),
            "installed_power_estimate_W": float(installed_power_estimate_W),
        },
    }
    with open(DERIVED_OUTPUT_PATH, "w") as f:
        yaml.dump(derived, f, sort_keys=False, default_flow_style=False)
    print(f"\nDerived design written to: {DERIVED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
