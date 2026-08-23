"""
main.py

Phase 1 demonstration script.

Loads the validation-rotor configuration, runs the hover BEMT solver at
one operating point, and prints a readable summary -- thrust, torque,
power, coefficients, figure of merit, convergence status, and a quick
angle-of-attack sweep across the blade.

*** NOTE ***
The RPM and collective pitch used here come from
config/validation_rotor.yaml, which are currently PLACEHOLDER values
(see the [REQUIRED] tags in that file). Replace them with the real
Knight & Hefner test conditions before treating any output of this
script as a validation result.

Run with:   python main.py
"""

import numpy as np
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover, solve_rotor_axial_flow
from src.limits import evaluate_limits
from src.performance import advance_ratio, rotor_to_propeller_coefficients


def load_config(path="config/validation_rotor.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()

    geom_cfg = cfg["geometry"]
    geometry = RotorGeometry(
        R=geom_cfg["R"],
        root_cutout=geom_cfg["root_cutout"],
        B=geom_cfg["B"],
        root_chord=geom_cfg["root_chord"],
        tip_chord=geom_cfg["tip_chord"],
        twist_root_deg=geom_cfg["twist_root_deg"],
        twist_tip_deg=geom_cfg["twist_tip_deg"],
    )

    atm_cfg = cfg["atmosphere"]
    atmosphere = isa_atmosphere(
        altitude_m=atm_cfg["altitude_m"],
        delta_isa_K=atm_cfg["delta_isa_K"],
    )

    op = cfg["operating_point"]
    Omega = op["rpm"] * 2 * np.pi / 60.0
    collective_mid_deg = 0.5 * (op["collective_deg_range"]["start"]
                                 + op["collective_deg_range"]["stop"])

    airfoil_config = cfg["airfoil"]
    n_stations = cfg["numerics"]["n_stations"]
    alpha_stall_deg = cfg["stall_criterion"]["alpha_stall_deg"]

    print("=" * 70)
    print("Milestone 1 -- Phase 2 BEMT demo (Knight & Hefner rotor)")
    print("Hover + axial forward flight, stall/Mach/convergence limits")
    print("=" * 70)
    print(f"R              = {geometry.R} m")
    print(f"root cutout    = {geometry.root_cutout} m")
    print(f"B (blades)     = {geometry.B}")
    print(f"chord          = {geometry.root_chord} m (rectangular)")
    print(f"RPM            = {op['rpm']}  [PLACEHOLDER, see config file]")
    print(f"collective     = {collective_mid_deg:.2f} deg  "
          f"[mid of PLACEHOLDER range, see config file]")
    print(f"atmosphere     = {atmosphere}")
    print("-" * 70)

    result = solve_rotor_hover(
        geometry=geometry,
        atmosphere_state=atmosphere,
        Omega=Omega,
        collective_rad=np.deg2rad(collective_mid_deg),
        airfoil_config=airfoil_config,
        n_stations=n_stations,
    )

    print(result)
    print("-" * 70)

    # --- Phase 2: proper stall / tip-Mach / convergence limits report ---
    mach_limit = cfg["mach_limit"]["mach_max"]
    limits_report = evaluate_limits(
        result, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit,
    )
    print("Phase 2 limits report (hover):")
    print(limits_report)
    print("-" * 70)

    # --- Phase 2: axial forward-flight (propeller mode) demo point ---
    fwd_cfg = cfg["forward_flight_demo"]
    V_axial_demo = fwd_cfg["V_axial_ms"]
    collective_demo_deg = fwd_cfg["collective_deg"]

    result_fwd = solve_rotor_axial_flow(
        geometry=geometry,
        atmosphere_state=atmosphere,
        Omega=Omega,
        collective_rad=np.deg2rad(collective_demo_deg),
        airfoil_config=airfoil_config,
        V_axial=V_axial_demo,
        n_stations=n_stations,
    )
    J = advance_ratio(V_axial_demo, Omega, geometry.R)
    CT_prop, CP_prop = rotor_to_propeller_coefficients(result_fwd.CT, result_fwd.CP)

    print(f"Axial forward-flight demo point  "
          f"[PLACEHOLDER V={V_axial_demo} m/s, collective={collective_demo_deg} deg]")
    print(result_fwd)
    print(f"advance ratio J   = {J:.4f}")
    print(f"CT_prop           = {CT_prop:.6f}")
    print(f"CP_prop           = {CP_prop:.6f}")
    print(f"propulsive eff.   = {result_fwd.eta_propulsive:.4f}")

    limits_report_fwd = evaluate_limits(
        result_fwd, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit,
    )
    print("\nPhase 2 limits report (forward flight demo point):")
    print(limits_report_fwd)
    print("-" * 70)

    tip_Mach = (Omega * geometry.R) / atmosphere.a
    print(f"tip Mach number (hover)      : {tip_Mach:.4f}")

    if not result.all_converged:
        n_not_conv = sum(1 for s in result.stations if not s.converged)
        print(f"*** WARNING: {n_not_conv} hover station(s) DID NOT CONVERGE ***")

    print("=" * 70)
    print("Phase 2 complete. Next: Phase 3 validates the solver against")
    print("Knight & Hefner experimental data (studies/validation.py) --")
    print("pending the DATA REQUIRED items listed in the README.")


if __name__ == "__main__":
    main()
