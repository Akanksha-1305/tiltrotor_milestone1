"""
taper_study.py

Design-variable study: effect of blade taper ratio on thrust, power,
and thrust/power ratio (brief Section 4.2).

Taper ratio (tip_chord / root_chord) is varied across the configurable
list in config/design_study.yaml -> taper_study.taper_ratios, holding
root_chord fixed at the baseline (validation rotor) value and R, B,
root_cutout, and twist fixed. Only tip_chord changes between runs.

Run with:  python studies/taper_study.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from studies.study_utils import run_sweep, make_sweep_plots, print_sweep_table

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "validation_rotor.yaml")
DESIGN_STUDY_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "design_study.yaml")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")


def build_geometries(baseline_cfg, taper_ratios):
    """
    Build one RotorGeometry per taper ratio, holding root_chord fixed
    at the baseline value and setting tip_chord = root_chord * ratio.
    """
    geometries = []
    root_chord = baseline_cfg["root_chord"]
    for ratio in taper_ratios:
        tip_chord = root_chord * ratio
        geom = RotorGeometry(
            R=baseline_cfg["R"], root_cutout=baseline_cfg["root_cutout"],
            B=baseline_cfg["B"], root_chord=root_chord, tip_chord=tip_chord,
            twist_root_deg=baseline_cfg["twist_root_deg"],
            twist_tip_deg=baseline_cfg["twist_tip_deg"],
        )
        geometries.append(geom)
    return geometries


def main():
    with open(VALIDATION_CONFIG_PATH) as f:
        validation_cfg = yaml.safe_load(f)
    with open(DESIGN_STUDY_CONFIG_PATH) as f:
        study_cfg = yaml.safe_load(f)

    geom_cfg = validation_cfg["geometry"]
    atm_cfg = validation_cfg["atmosphere"]
    airfoil_config = validation_cfg["airfoil"]
    n_stations = validation_cfg["numerics"]["n_stations"]

    atmosphere = isa_atmosphere(atm_cfg["altitude_m"], atm_cfg["delta_isa_K"])
    Omega = study_cfg["operating_point"]["rpm"] * 2 * np.pi / 60.0
    collective_rad = np.deg2rad(study_cfg["operating_point"]["collective_deg"])

    taper_ratios = study_cfg["taper_study"]["taper_ratios"]
    geometries = build_geometries(geom_cfg, taper_ratios)

    points = run_sweep(
        variable_values=taper_ratios, geometry_list=geometries,
        atmosphere_state=atmosphere, Omega=Omega, collective_rad=collective_rad,
        airfoil_config=airfoil_config, n_stations=n_stations,
    )

    print("=" * 70)
    print("Phase 4: taper-ratio design-variable study")
    print(f"[PLACEHOLDER operating point: RPM={study_cfg['operating_point']['rpm']}, "
          f"collective={study_cfg['operating_point']['collective_deg']} deg]")
    print(f"root_chord held fixed at {geom_cfg['root_chord']} m")
    print("=" * 70)
    print_sweep_table(points, variable_name="taper")

    if not all(p.all_converged for p in points):
        print("*** WARNING: at least one sweep point did not converge. ***")

    plot_paths = make_sweep_plots(
        points, variable_name="Taper ratio (tip/root chord)", variable_units="",
        study_name="taper_study", plots_dir=PLOTS_DIR,
    )
    print("-" * 70)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")
    print("=" * 70)


if __name__ == "__main__":
    main()
