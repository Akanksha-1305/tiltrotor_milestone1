"""
twist_study.py

Design-variable study: effect of linear blade twist on thrust, power,
and thrust/power ratio (brief Section 4.3).

twist_root_deg is held fixed at 0 for every case; twist_tip_deg is
swept directly through the configurable list in
config/design_study.yaml -> twist_study.twist_tip_deg_values.
NEGATIVE twist_tip_deg = WASHOUT (tip pitched lower than root, the
conventional load-alleviating twist distribution). R, root_cutout, B,
and chord are held fixed at the baseline (validation rotor) values.

Sign-convention note: src/geometry.py's RotorGeometry.total_twist_deg
property is defined as (twist_root - twist_tip), i.e. POSITIVE for
washout under that property's convention -- the OPPOSITE sign to the
twist_tip_deg values swept here. This script sweeps twist_tip_deg
directly (with twist_root fixed at 0) to avoid exactly this kind of
sign confusion; the self-check below cross-validates the relationship
explicitly so the two conventions are never silently mixed up.

Run with:  python studies/twist_study.py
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


def build_geometries(baseline_cfg, twist_tip_deg_values):
    """
    Build one RotorGeometry per twist_tip_deg value, holding R,
    root_cutout, B, and chord fixed at the baseline values, and
    twist_root_deg fixed at 0.0.
    """
    geometries = []
    for twist_tip_deg in twist_tip_deg_values:
        geom = RotorGeometry(
            R=baseline_cfg["R"], root_cutout=baseline_cfg["root_cutout"],
            B=baseline_cfg["B"], root_chord=baseline_cfg["root_chord"],
            tip_chord=baseline_cfg["tip_chord"],
            twist_root_deg=0.0, twist_tip_deg=twist_tip_deg,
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

    twist_tip_deg_values = study_cfg["twist_study"]["twist_tip_deg_values"]
    geometries = build_geometries(geom_cfg, twist_tip_deg_values)

    # Sign-convention cross-check: geometry.total_twist_deg (root - tip)
    # must equal -twist_tip_deg here, since twist_root is fixed at 0.
    # This makes the sign relationship explicit and tested, rather than
    # trusting it silently (this is exactly the kind of mismatch that
    # produced a labeling bug in an earlier version of this script).
    for geom, twist_tip_deg in zip(geometries, twist_tip_deg_values):
        assert abs(geom.total_twist_deg - (-twist_tip_deg)) < 1e-9, (
            f"Sign-convention mismatch: geom.total_twist_deg="
            f"{geom.total_twist_deg}, expected {-twist_tip_deg}"
        )

    points = run_sweep(
        variable_values=twist_tip_deg_values, geometry_list=geometries,
        atmosphere_state=atmosphere, Omega=Omega, collective_rad=collective_rad,
        airfoil_config=airfoil_config, n_stations=n_stations,
    )

    print("=" * 70)
    print("Phase 4: linear-twist design-variable study")
    print(f"[PLACEHOLDER operating point: RPM={study_cfg['operating_point']['rpm']}, "
          f"collective={study_cfg['operating_point']['collective_deg']} deg]")
    print("twist_root_deg = 0.0 fixed; twist_tip_deg swept below "
          "(negative = washout, tip pitched lower than root)")
    print("=" * 70)
    print_sweep_table(points, variable_name="twist_tip[deg]")

    if not all(p.all_converged for p in points):
        print("*** WARNING: at least one sweep point did not converge. ***")

    plot_paths = make_sweep_plots(
        points, variable_name="Blade tip twist (root fixed at 0)",
        variable_units="deg", study_name="twist_study", plots_dir=PLOTS_DIR,
    )
    print("-" * 70)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")
    print("-" * 70)
    print("DISCUSSION NOTE: collective is held FIXED across this sweep (at "
          "the root, since twist_root_deg=0), so increasing washout directly "
          "reduces tip pitch and hence thrust/FM here -- a real trimmed "
          "rotor would typically increase collective to recover thrust as "
          "washout increases, trading some of this apparent FM change for "
          "reduced tip loading at the SAME thrust instead. At the most "
          "extreme washout value the tip AoA goes negative enough to reverse "
          "sign and produce negative net thrust; this is an artifact of NOT "
          "re-trimming collective, not a solver error -- discuss this "
          "trade-off explicitly in the report (brief Section 4.3: 'Discuss').")
    print("=" * 70)


if __name__ == "__main__":
    main()
