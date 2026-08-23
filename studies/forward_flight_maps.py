"""
forward_flight_maps.py

Phase 6.2: axial forward-flight (propeller mode) performance maps for
the Phase 5 tiltrotor design (brief Section 6.2 / Task 7).

Uses the DERIVED rotor geometry from config/aircraft_derived.yaml and
the cruise RPM from the RPM schedule. At each of several advance
ratios J, sweeps collective and reports CT, CP (propeller convention),
propulsive efficiency, max blade angle-of-attack, and feasibility
(stall/Mach/convergence). For each J, identifies the highest-efficiency
FEASIBLE collective setting as a candidate operating point, then
proposes an overall cruise design point among those.

Run with:  python studies/forward_flight_maps.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_axial_flow
from src.limits import evaluate_limits
from src.performance import advance_ratio, rotor_to_propeller_coefficients

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIRCRAFT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft.yaml")
DERIVED_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft_derived.yaml")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

# PROJECT ASSUMPTION sweep ranges. Advance ratio J = V/(nD). At the
# cruise RPM this rotor's nD ~= 52 m/s (computed, not assumed -- see
# main() printout), so J=0.5..2.5 spans roughly 26-130 m/s
# (51-253 kt), covering typical helicopter-speed through fast-cruise
# MEDEVAC tiltrotor speeds.
#
# The collective range swept (10-65 deg) is wide because, as forward
# speed rises at a FIXED cruise RPM, the blade needs steadily more
# pitch to keep producing positive thrust efficiently -- this is normal
# variable-pitch-propeller behaviour (a real governor increases
# collective with power-lever/airspeed automatically), not a design
# flaw. 65 deg is adopted as an upper bound representative of a
# proprotor's practical feathering range. An earlier version of this
# script swept only 8-34 deg and concluded (wrongly) that the design
# could barely exceed 51 kt -- that was a sweep-range bug, not a real
# performance limit; corrected here after diagnosing it by hand.
J_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5]
COLLECTIVE_SWEEP_DEG = np.linspace(10.0, 65.0, 34)


def load_design():
    if not os.path.exists(DERIVED_PATH):
        raise FileNotFoundError(
            f"{DERIVED_PATH} not found -- run studies/rotor_design.py "
            f"first to generate the derived aircraft/rotor design."
        )
    with open(AIRCRAFT_CONFIG_PATH) as f:
        aircraft_cfg = yaml.safe_load(f)
    with open(DERIVED_PATH) as f:
        derived = yaml.safe_load(f)
    return aircraft_cfg, derived


def build_geometry(derived):
    g = derived["rotor_geometry"]
    return RotorGeometry(
        R=g["R_m"], root_cutout=g["root_cutout_m"], B=g["B"],
        root_chord=g["root_chord_m"], tip_chord=g["tip_chord_m"],
        twist_root_deg=g["twist_root_deg"], twist_tip_deg=g["twist_tip_deg"],
    )


def sweep_J(J, geometry, atmosphere, Omega, airfoil_config, n_stations,
            alpha_stall_deg, mach_limit):
    """Collective sweep at one advance ratio J, returning per-point
    results plus the best-efficiency feasible point."""
    V_axial = J * (Omega / (2 * np.pi)) * (2 * geometry.R)

    CT_prop_list, CP_prop_list, eta_list = [], [], []
    max_alpha_deg_list, feasible_list = [], []

    for c_deg in COLLECTIVE_SWEEP_DEG:
        result = solve_rotor_axial_flow(
            geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
            collective_rad=np.deg2rad(c_deg), airfoil_config=airfoil_config,
            V_axial=V_axial, n_stations=n_stations,
        )
        report = evaluate_limits(result, alpha_stall_deg=alpha_stall_deg,
                                 mach_limit=mach_limit)
        CT_prop, CP_prop = rotor_to_propeller_coefficients(result.CT, result.CP)
        CT_prop_list.append(CT_prop)
        CP_prop_list.append(CP_prop)
        eta_list.append(result.eta_propulsive)
        max_alpha_deg_list.append(np.rad2deg(report.stall_report.max_alpha_rad))
        feasible_list.append(report.feasible and result.T > 0.0)

    sweep = {
        "J": J, "V_axial": V_axial, "collective_deg": COLLECTIVE_SWEEP_DEG,
        "CT_prop": np.array(CT_prop_list), "CP_prop": np.array(CP_prop_list),
        "eta": np.array(eta_list), "max_alpha_deg": np.array(max_alpha_deg_list),
        "feasible": np.array(feasible_list),
    }

    # Best feasible operating point at this J: highest propulsive
    # efficiency among feasible, positive-thrust points.
    feasible_mask = sweep["feasible"]
    if feasible_mask.any():
        eta_feasible = sweep["eta"].copy()
        eta_feasible[~feasible_mask] = -np.inf
        i_best = int(np.argmax(eta_feasible))
        sweep["best_point"] = {
            "collective_deg": float(COLLECTIVE_SWEEP_DEG[i_best]),
            "eta": float(sweep["eta"][i_best]),
            "CT_prop": float(sweep["CT_prop"][i_best]),
            "CP_prop": float(sweep["CP_prop"][i_best]),
        }
    else:
        sweep["best_point"] = None

    return sweep


def make_plots(all_sweeps, plots_dir=PLOTS_DIR):
    os.makedirs(plots_dir, exist_ok=True)
    paths = []

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax_CT, ax_CP, ax_eta, ax_alpha = axes.flatten()

    for J, sweep in all_sweeps.items():
        label = f"J={J:.2f}"
        ax_CT.plot(sweep["collective_deg"], sweep["CT_prop"], "o-", label=label, markersize=3)
        ax_CP.plot(sweep["collective_deg"], sweep["CP_prop"], "o-", label=label, markersize=3)
        eta_plot = np.where(sweep["eta"] > 0, sweep["eta"], np.nan)
        ax_eta.plot(sweep["collective_deg"], eta_plot, "o-", label=label, markersize=3)
        ax_alpha.plot(sweep["collective_deg"], sweep["max_alpha_deg"], "o-", label=label, markersize=3)

    ax_CT.set_xlabel("Collective, deg"); ax_CT.set_ylabel("$C_{T,prop}$")
    ax_CT.set_title("Propeller thrust coefficient vs. collective")
    ax_CT.axhline(0, color="gray", linewidth=0.8)
    ax_CT.grid(True, alpha=0.3); ax_CT.legend(fontsize=8)

    ax_CP.set_xlabel("Collective, deg"); ax_CP.set_ylabel("$C_{P,prop}$")
    ax_CP.set_title("Propeller power coefficient vs. collective")
    ax_CP.grid(True, alpha=0.3); ax_CP.legend(fontsize=8)

    ax_eta.set_xlabel("Collective, deg"); ax_eta.set_ylabel("Propulsive efficiency")
    ax_eta.set_title("Propulsive efficiency vs. collective")
    ax_eta.set_ylim(0, 1)
    ax_eta.grid(True, alpha=0.3); ax_eta.legend(fontsize=8)

    ax_alpha.set_xlabel("Collective, deg"); ax_alpha.set_ylabel("Max blade AoA, deg")
    ax_alpha.set_title("Max angle of attack vs. collective")
    ax_alpha.axhline(12.0, color="red", linestyle="--", linewidth=1, label="stall threshold")
    ax_alpha.grid(True, alpha=0.3); ax_alpha.legend(fontsize=8)

    fig.suptitle("Phase 6.2: Axial forward-flight (propeller mode) performance maps")
    fig.tight_layout()
    path = os.path.join(plots_dir, "forward_flight_maps.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # Efficiency vs J at each sweep's best feasible point -- the
    # "feasible operating envelope" summary plot the brief asks for.
    fig, ax = plt.subplots(figsize=(7, 5))
    Js, etas = [], []
    for J, sweep in all_sweeps.items():
        if sweep["best_point"] is not None:
            Js.append(J)
            etas.append(sweep["best_point"]["eta"])
    ax.plot(Js, etas, "o-", color="tab:green")
    ax.set_xlabel("Advance ratio J")
    ax.set_ylabel("Best feasible propulsive efficiency")
    ax.set_title("Best feasible propulsive efficiency vs. advance ratio")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path2 = os.path.join(plots_dir, "forward_flight_envelope.png")
    fig.savefig(path2, dpi=150)
    plt.close(fig)
    paths.append(path2)

    return paths


def main():
    aircraft_cfg, derived = load_design()
    geometry = build_geometry(derived)
    RPM_cruise = derived["rpm_schedule"]["cruise_rpm"]
    Omega = RPM_cruise * 2 * np.pi / 60.0
    airfoil_config = aircraft_cfg["airfoil"]
    n_stations = aircraft_cfg["numerics"]["n_stations"]
    alpha_stall_deg = aircraft_cfg["stall_criterion"]["alpha_stall_deg"]
    mach_limit = aircraft_cfg["mach_limit"]["mach_max"]
    atmosphere = isa_atmosphere(aircraft_cfg["atmosphere"]["altitude_m"],
                                aircraft_cfg["atmosphere"]["delta_isa_K"])

    print("=" * 70)
    print("Phase 6.2: Axial forward-flight (propeller mode) performance maps")
    print(f"Rotor: R={geometry.R:.2f} m, B={geometry.B}, "
          f"RPM_cruise={RPM_cruise:.1f} ({Omega:.2f} rad/s)")
    print("=" * 70)

    all_sweeps = {}
    best_overall = None
    for J in J_SWEEP:
        sweep = sweep_J(J, geometry, atmosphere, Omega, airfoil_config,
                        n_stations, alpha_stall_deg, mach_limit)
        all_sweeps[J] = sweep

        V = sweep["V_axial"]
        n_feasible = sweep["feasible"].sum()
        print(f"\nJ={J:.2f}  (V={V:.1f} m/s, {V*1.94384:.0f} kt)")
        print(f"  Feasible collective points: {n_feasible}/{len(COLLECTIVE_SWEEP_DEG)}")
        if sweep["best_point"] is not None:
            bp = sweep["best_point"]
            print(f"  Best feasible point: collective={bp['collective_deg']:.1f} deg, "
                  f"eta={bp['eta']:.4f}, CT_prop={bp['CT_prop']:.5f}, "
                  f"CP_prop={bp['CP_prop']:.5f}")
            if best_overall is None or bp["eta"] > best_overall["eta"]:
                best_overall = {**bp, "J": J, "V_axial": V}
        else:
            print("  No feasible point at this advance ratio.")

    print("-" * 70)
    if best_overall is not None:
        print(f"PROPOSED CRUISE OPERATING POINT (brief Task 7: 'identify a "
              f"suitable cruise operating point'):")
        print(f"  J={best_overall['J']:.2f}, V={best_overall['V_axial']:.1f} m/s "
              f"({best_overall['V_axial']*1.94384:.0f} kt)")
        print(f"  collective={best_overall['collective_deg']:.1f} deg, "
              f"propulsive efficiency={best_overall['eta']:.4f}")
    else:
        print("*** No feasible cruise point found across the swept J range. ***")
    print("-" * 70)

    plot_paths = make_plots(all_sweeps)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")
    print("=" * 70)


if __name__ == "__main__":
    main()
