"""
rotor_benchmarking.py

Phase 6.3: compare the Phase 5 designed rotor against two real,
documented proprotors -- the Bell/NASA XV-15 (research tiltrotor,
near-identical radius to our design) and the Bell-Boeing V-22 (larger
production tiltrotor) -- using nondimensional parameters, per brief
Section 6.3 ("Compare the designed rotor with...tiltrotor rotors...
using suitable nondimensional parameters...discuss important
differences").

Reference data comes from config/comparable_rotors.yaml, where every
number is tagged [CITED] (from a specific source) or [DERIVED] (computed
by us from cited raw data) -- see that file for sources. This script
does not invent or look up any additional aircraft data itself.

Nondimensional comparison parameters used (all naturally normalize for
absolute size):
    - Solidity sigma
    - Disk loading (same units, N/m^2, so directly comparable regardless
      of absolute size)
    - Hover tip Mach number
    - Figure of Merit (hover efficiency)
    - Propulsive efficiency (cruise, where available)

Run with:  python studies/rotor_benchmarking.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DERIVED_PATH = os.path.join(PROJECT_ROOT, "config", "aircraft_derived.yaml")
COMPARABLE_PATH = os.path.join(PROJECT_ROOT, "config", "comparable_rotors.yaml")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

G = 9.80665
A_SEA_LEVEL = 340.29


def load_data():
    if not os.path.exists(DERIVED_PATH):
        raise FileNotFoundError(
            f"{DERIVED_PATH} not found -- run studies/rotor_design.py first."
        )
    with open(DERIVED_PATH) as f:
        derived = yaml.safe_load(f)
    with open(COMPARABLE_PATH) as f:
        comparable = yaml.safe_load(f)
    return derived, comparable


def our_design_metrics(derived):
    g = derived["rotor_geometry"]
    hp = derived["hover_design_point"]
    T_per_rotor = hp["thrust_per_rotor_N"]
    A = np.pi * g["R_m"] ** 2
    DL = T_per_rotor / A
    return {
        "name": "This project's design (Phase 5)",
        "R_m": g["R_m"], "B": g["B"], "solidity": g["solidity"],
        "disk_loading_N_m2": DL, "tip_mach": hp["tip_mach"], "FM": hp["FM"],
        "eta_cruise": None,  # filled in by caller if forward-flight maps were run
    }


def xv15_metrics(cfg):
    x = cfg["xv15"]
    W = x["gross_mass_kg"] * G
    T_per_rotor = W / 2.0  # twin rotor, equal share in hover
    A = np.pi * x["R_m"] ** 2
    DL = T_per_rotor / A  # [DERIVED] from cited gross mass and radius
    Omega = x["hover_rpm"] * 2 * np.pi / 60.0
    Vtip = Omega * x["R_m"]
    tip_mach = Vtip / A_SEA_LEVEL  # [DERIVED]
    return {
        "name": x["name"], "R_m": x["R_m"], "B": x["B"],
        "solidity": x["solidity"], "disk_loading_N_m2": DL,
        "tip_mach": tip_mach, "FM": None, "eta_cruise": None,
    }


def v22_metrics(cfg):
    v = cfg["v22"]
    tip_mach = v["hover_tip_speed_m_s"] / A_SEA_LEVEL  # [DERIVED]
    return {
        "name": v["name"], "R_m": v["R_m"], "B": v["B"],
        "solidity": None,  # deliberately omitted -- see comparable_rotors.yaml notes
        "disk_loading_N_m2": None,  # not computed -- no cited gross weight used here
        "tip_mach": tip_mach, "FM": v["FM_isolated_rotor_test"],
        "FM_baseline": v["FM_baseline_flight_blade"],
        "eta_cruise": v["eta_cruise_baseline_blade"],
    }


def print_comparison_table(rows):
    fields = [
        ("R_m", "R [m]", "{:.2f}"),
        ("B", "B", "{}"),
        ("solidity", "sigma", "{:.3f}"),
        ("disk_loading_N_m2", "DL [N/m^2]", "{:.0f}"),
        ("tip_mach", "M_tip (hover)", "{:.3f}"),
        ("FM", "FM (hover)", "{:.3f}"),
        ("eta_cruise", "eta (cruise)", "{:.3f}"),
    ]
    name_w = max(len(r["name"]) for r in rows) + 2
    header = f"{'':{name_w}s}" + "".join(f"{label:>15s}" for _, label, _ in fields)
    print(header)
    for r in rows:
        line = f"{r['name']:{name_w}s}"
        for key, _, fmt in fields:
            val = r.get(key)
            line += f"{(fmt.format(val) if val is not None else '--'):>15s}"
        print(line)


def make_plot(rows, plots_dir=PLOTS_DIR):
    os.makedirs(plots_dir, exist_ok=True)
    names = [r["name"].split("(")[0].strip() for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    ax = axes[0]
    vals = [r["disk_loading_N_m2"] for r in rows]
    mask = [v is not None for v in vals]
    ax.bar([n for n, m in zip(names, mask) if m], [v for v, m in zip(vals, mask) if m],
          color=["tab:blue", "tab:orange", "tab:green"][:sum(mask)])
    ax.set_ylabel("Disk loading, N/m$^2$")
    ax.set_title("Disk loading")
    ax.tick_params(axis="x", rotation=20)

    ax = axes[1]
    vals = [r["tip_mach"] for r in rows]
    mask = [v is not None for v in vals]
    ax.bar([n for n, m in zip(names, mask) if m], [v for v, m in zip(vals, mask) if m],
          color=["tab:blue", "tab:orange", "tab:green"][:sum(mask)])
    ax.set_ylabel("Hover tip Mach")
    ax.set_title("Hover tip Mach number")
    ax.tick_params(axis="x", rotation=20)

    ax = axes[2]
    vals = [r["FM"] for r in rows]
    mask = [v is not None for v in vals]
    ax.bar([n for n, m in zip(names, mask) if m], [v for v, m in zip(vals, mask) if m],
          color=["tab:blue", "tab:orange", "tab:green"][:sum(mask)])
    ax.set_ylabel("Figure of Merit")
    ax.set_title("Hover Figure of Merit")
    ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Phase 6.3: Comparable-rotor benchmarking")
    fig.tight_layout()
    path = os.path.join(plots_dir, "rotor_benchmarking.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def main():
    derived, comparable = load_data()

    ours = our_design_metrics(derived)
    xv15 = xv15_metrics(comparable)
    v22 = v22_metrics(comparable)
    rows = [ours, xv15, v22]

    print("=" * 100)
    print("Phase 6.3: Comparable-rotor benchmarking")
    print("=" * 100)
    print_comparison_table(rows)
    print("-" * 100)

    print("DISCUSSION (brief Section 6.3: 'discuss important differences'):")
    print(f"  - Radius: our design (R={ours['R_m']:.2f} m) is nearly IDENTICAL in size to")
    print(f"    the XV-15 (R={xv15['R_m']:.2f} m) -- a {abs(ours['R_m']-xv15['R_m'])/xv15['R_m']:.1%} difference --")
    print("    making it the most size-matched comparison available and the most")
    print("    meaningful for direct nondimensional comparison. The V-22")
    print(f"    (R={v22['R_m']:.2f} m) is {v22['R_m']/ours['R_m']:.2f}x our radius -- a genuinely")
    print("    larger-scale design, so its numbers should be read as a scaling")
    print("    trend check, not a like-for-like comparison.")
    print(f"  - Solidity: our design (sigma={ours['solidity']:.3f}) is "
          f"{ours['solidity']/xv15['solidity']:.2f}x the XV-15's cited")
    print(f"    sigma={xv15['solidity']:.3f} -- i.e. LOWER solidity than the XV-15, despite")
    print("    our design's much lower disk loading (Section 5, PROJECT ASSUMPTION for")
    print("    MEDEVAC downwash, ~479 vs XV-15's derived ~732 N/m^2). This is because")
    print("    lower disk loading also lowers CT at the design point, and solidity is")
    print("    sized from CT/sigma_target -- a lower CT at the same target CT/sigma")
    print("    needs less blade area, not more. A real design would likely need a")
    print("    lower CT/sigma target (thicker margin from stall) at this disk loading")
    print("    to compensate, which would raise the required solidity again.")
    print(f"  - Hover tip Mach: ours={ours['tip_mach']:.3f} vs. XV-15={xv15['tip_mach']:.3f} vs.")
    print(f"    V-22={v22['tip_mach']:.3f} -- our design's assumed 0.60 hover tip Mach target")
    print("    (Section 5, PROJECT ASSUMPTION) sits close to the V-22's actual cited hover")
    print("    tip speed, but noticeably below the XV-15's -- suggesting our target,")
    print("    while unverified against any specific aircraft, at least lands in a")
    print("    realistic band for full-scale proprotors rather than an implausible one.")
    print(f"  - Figure of Merit: ours={ours['FM']:.3f} is well below the V-22's cited")
    print(f"    isolated-rotor-test FM={v22['FM']:.3f} (or its baseline flight-blade")
    print(f"    FM={v22.get('FM_baseline'):.3f}) -- consistent with the Phase 5 design")
    print("    rationale's own caveat that the simplistic linear Knight & Hefner")
    print("    airfoil model and untuned single-point twist/taper underperform a")
    print("    real proprotor's dedicated airfoil and multipoint-optimized blade.")
    print("=" * 100)

    plot_paths = make_plot(rows)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
