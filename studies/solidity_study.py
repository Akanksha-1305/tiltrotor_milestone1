"""
solidity_study.py

Design-variable study: effect of rotor solidity on thrust, power, and
thrust/power ratio (brief Section 4.1).

Solidity is varied CONTINUOUSLY by scaling the baseline (validation
rotor) chord by the configurable factors in
config/design_study.yaml -> solidity_study.chord_scale_factors, holding
blade number B fixed at the baseline value from
config/validation_rotor.yaml. (The brief also permits varying blade
number directly -- see the DISCUSSION note printed at the end of this
script for why chord scaling was chosen instead.)

Run with:  python studies/solidity_study.py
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


def build_geometries(baseline_cfg, chord_scale_factors):
    """
    Build one RotorGeometry per chord scale factor, holding R,
    root_cutout, B, and twist fixed at the baseline values, scaling
    both root_chord and tip_chord together (so the blade stays
    rectangular/untapered, isolating solidity from taper).
    """
    geometries = []
    solidities = []
    for factor in chord_scale_factors:
        chord = baseline_cfg["root_chord"] * factor
        geom = RotorGeometry(
            R=baseline_cfg["R"], root_cutout=baseline_cfg["root_cutout"],
            B=baseline_cfg["B"], root_chord=chord, tip_chord=chord,
            twist_root_deg=baseline_cfg["twist_root_deg"],
            twist_tip_deg=baseline_cfg["twist_tip_deg"],
        )
        geometries.append(geom)
        solidities.append(geom.solidity)
    return geometries, solidities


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

    chord_scale_factors = study_cfg["solidity_study"]["chord_scale_factors"]
    geometries, solidities = build_geometries(geom_cfg, chord_scale_factors)

    points = run_sweep(
        variable_values=solidities, geometry_list=geometries,
        atmosphere_state=atmosphere, Omega=Omega, collective_rad=collective_rad,
        airfoil_config=airfoil_config, n_stations=n_stations,
    )

    print("=" * 70)
    print("Phase 4: solidity design-variable study")
    print(f"[PLACEHOLDER operating point: RPM={study_cfg['operating_point']['rpm']}, "
          f"collective={study_cfg['operating_point']['collective_deg']} deg]")
    print("=" * 70)
    print_sweep_table(points, variable_name="sigma")

    if not all(p.all_converged for p in points):
        print("*** WARNING: at least one sweep point did not converge. ***")

    plot_paths = make_sweep_plots(
        points, variable_name="Solidity", variable_units="",
        study_name="solidity_study", plots_dir=PLOTS_DIR,
    )
    print("-" * 70)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")

    print("-" * 70)
    print("DISCUSSION NOTE: solidity was varied here by scaling chord at "
          "fixed blade number B, giving a continuous sweep. The brief also "
          "permits varying blade number B directly (discrete, {2,3,4,5}); "
          "that alternative is not run automatically here since it only "
          "gives 4 discrete points and changes induced-loss behaviour "
          "(via the Prandtl B-dependence) at the same time as solidity, "
          "which muddies isolating the solidity effect. Both views should "
          "be discussed in the report (brief Section 4.1: 'Discuss').")
    print("=" * 70)


if __name__ == "__main__":
    main()
