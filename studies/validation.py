"""
validation.py

Compare BEMT hover predictions against the Knight & Hefner (1937)
experimental dataset, per brief Section 3 ("BEMT Validation against
Experimental Data").

*** DATA REQUIRED ***
This script reads data/validation/knight_hefner_experiment.csv, which
is NOT included in this repository (see data/validation/README.md for
the exact format required). If that file is missing, this script
prints a clear DATA REQUIRED message and exits WITHOUT fabricating any
numbers -- it never substitutes synthetic or invented data for a
missing real dataset.

What this script does, once real data is supplied
-----------------------------------------------------
1. Reads config/validation_rotor.yaml for the rotor geometry, airfoil
   model, atmosphere, and RPM (all must be the REAL Knight & Hefner
   test conditions -- see the [REQUIRED] tags in that file).
2. Reads the experimental CSV: collective_deg, CT_exp, CQ_exp, CP_exp,
   FM_exp (CQ_exp/FM_exp may be blank; FM is derived from CT/CP if
   FM_exp is not supplied -- this transformation is reported explicitly,
   per brief Section 3.1's requirement to document any transformations
   needed to reconcile coefficient definitions).
3. Runs the BEMT hover solver at each experimental collective angle,
   using the SAME RPM/geometry/airfoil as the experiment.
4. Computes RMSE and MAE (brief requires at least two error metrics)
   between BEMT and experimental CT and CP.
5. Plots BEMT curves against experimental markers for CT, CP (or CQ),
   and FM vs. collective, saved to plots/.
6. Prints a summary table and the error metrics to the console.

This script does NOT attempt to write the "Observations and model
limitations" discussion required by brief Section 3.4 -- that is
engineering judgement for the report, informed by the numbers/plots
this script produces.
"""

import os
import sys

# Allow running this script directly (`python studies/validation.py`) from
# anywhere by putting the project root on sys.path, since it lives in a
# subfolder and needs to import the top-level `src` package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend for script/CI use
import matplotlib.pyplot as plt
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover
from src.metrics import rmse, mae

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "validation_rotor.yaml")
DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "validation",
                                  "knight_hefner_experiment.csv")
DEFAULT_PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

REQUIRED_COLUMNS = ["collective_deg", "CT_exp", "CQ_exp", "CP_exp", "FM_exp"]


def load_config(path=DEFAULT_CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_experimental_data(path=DEFAULT_DATA_PATH):
    """
    Load the experimental CSV. Raises a clear, actionable error
    (never fabricates data) if the file is missing or malformed.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n\n*** DATA REQUIRED ***\n"
            f"Experimental validation data not found at: {path}\n"
            f"This file must contain digitized Knight & Hefner (1937) "
            f"results with columns:\n"
            f"    {', '.join(REQUIRED_COLUMNS)}\n"
            f"See data/validation/README.md for the exact format and "
            f"what needs to be supplied.\n"
            f"No results have been computed -- nothing is fabricated in "
            f"place of this missing data.\n"
        )

    df = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Experimental CSV at {path} is missing required column(s): "
            f"{missing_cols}. Required columns: {REQUIRED_COLUMNS}"
        )
    if df.empty:
        raise ValueError(f"Experimental CSV at {path} contains no data rows.")

    # FM_exp is allowed to be blank; derive it from CT_exp/CP_exp if so,
    # and report explicitly that this transformation was applied (brief
    # Section 3.1 requirement).
    if df["FM_exp"].isna().any():
        missing_fm_mask = df["FM_exp"].isna()
        derived = (df.loc[missing_fm_mask, "CT_exp"] ** 1.5
                   / (np.sqrt(2.0) * df.loc[missing_fm_mask, "CP_exp"]))
        df.loc[missing_fm_mask, "FM_exp"] = derived
        print(f"[TRANSFORMATION APPLIED] {missing_fm_mask.sum()} row(s) had no "
              f"FM_exp reported; derived via FM = CT_exp^1.5 / (sqrt(2)*CP_exp).")

    return df


def run_bemt_at_experimental_points(df, cfg):
    """
    Run the BEMT hover solver at every collective angle in the
    experimental dataset, using the geometry/RPM/airfoil/atmosphere
    from cfg. Returns df with BEMT columns appended.
    """
    geom_cfg = cfg["geometry"]
    geometry = RotorGeometry(
        R=geom_cfg["R"], root_cutout=geom_cfg["root_cutout"], B=geom_cfg["B"],
        root_chord=geom_cfg["root_chord"], tip_chord=geom_cfg["tip_chord"],
        twist_root_deg=geom_cfg["twist_root_deg"], twist_tip_deg=geom_cfg["twist_tip_deg"],
    )
    atm_cfg = cfg["atmosphere"]
    atmosphere = isa_atmosphere(atm_cfg["altitude_m"], atm_cfg["delta_isa_K"])
    Omega = cfg["operating_point"]["rpm"] * 2 * np.pi / 60.0
    airfoil_config = cfg["airfoil"]
    n_stations = cfg["numerics"]["n_stations"]

    CT_bemt, CQ_bemt, CP_bemt, FM_bemt, converged_flags = [], [], [], [], []
    for collective_deg in df["collective_deg"]:
        result = solve_rotor_hover(
            geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
            collective_rad=np.deg2rad(collective_deg),
            airfoil_config=airfoil_config, n_stations=n_stations,
        )
        CT_bemt.append(result.CT)
        CQ_bemt.append(result.CQ)
        CP_bemt.append(result.CP)
        FM_bemt.append(result.FM)
        converged_flags.append(result.all_converged)

    df = df.copy()
    df["CT_bemt"] = CT_bemt
    df["CQ_bemt"] = CQ_bemt
    df["CP_bemt"] = CP_bemt
    df["FM_bemt"] = FM_bemt
    df["bemt_converged"] = converged_flags
    return df


def compute_error_metrics(df):
    """
    Compute RMSE and MAE between BEMT and experimental CT and CP
    (brief requires at least two metrics; RMSE and MAE are both
    well-defined even where CT/CP pass through small/zero values,
    unlike MAPE -- see src/metrics.py docstring).
    """
    metrics = {
        "CT_RMSE": rmse(df["CT_bemt"], df["CT_exp"]),
        "CT_MAE": mae(df["CT_bemt"], df["CT_exp"]),
        "CP_RMSE": rmse(df["CP_bemt"], df["CP_exp"]),
        "CP_MAE": mae(df["CP_bemt"], df["CP_exp"]),
    }
    return metrics


def make_plots(df, plots_dir=DEFAULT_PLOTS_DIR):
    os.makedirs(plots_dir, exist_ok=True)

    # --- Thrust coefficient vs collective ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["collective_deg"], df["CT_bemt"], "-", label="BEMT", color="tab:blue")
    ax.plot(df["collective_deg"], df["CT_exp"], "o", label="Experiment "
            "(Knight & Hefner, 1937)", color="tab:red")
    ax.set_xlabel("Collective pitch, deg")
    ax.set_ylabel("Thrust coefficient, $C_T$")
    ax.set_title("BEMT vs. experimental thrust coefficient")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "validation_CT_vs_collective.png"), dpi=150)
    plt.close(fig)

    # --- Power coefficient vs collective ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["collective_deg"], df["CP_bemt"], "-", label="BEMT", color="tab:blue")
    ax.plot(df["collective_deg"], df["CP_exp"], "o", label="Experiment "
            "(Knight & Hefner, 1937)", color="tab:red")
    ax.set_xlabel("Collective pitch, deg")
    ax.set_ylabel("Power coefficient, $C_P$")
    ax.set_title("BEMT vs. experimental power coefficient")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "validation_CP_vs_collective.png"), dpi=150)
    plt.close(fig)

    # --- Figure of merit vs collective ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["collective_deg"], df["FM_bemt"], "-", label="BEMT", color="tab:blue")
    ax.plot(df["collective_deg"], df["FM_exp"], "o", label="Experiment "
            "(Knight & Hefner, 1937)", color="tab:red")
    ax.set_xlabel("Collective pitch, deg")
    ax.set_ylabel("Figure of Merit, FM")
    ax.set_title("BEMT vs. experimental figure of merit")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "validation_FM_vs_collective.png"), dpi=150)
    plt.close(fig)

    return [
        os.path.join(plots_dir, "validation_CT_vs_collective.png"),
        os.path.join(plots_dir, "validation_CP_vs_collective.png"),
        os.path.join(plots_dir, "validation_FM_vs_collective.png"),
    ]


def main():
    cfg = load_config()

    try:
        df_exp = load_experimental_data()
    except FileNotFoundError as e:
        print(str(e))
        sys.exit(1)

    df = run_bemt_at_experimental_points(df_exp, cfg)

    if not df["bemt_converged"].all():
        n_bad = (~df["bemt_converged"]).sum()
        print(f"*** WARNING: BEMT did not converge at {n_bad} of "
              f"{len(df)} experimental point(s). Inspect those rows "
              f"before trusting the comparison. ***")

    metrics = compute_error_metrics(df)

    print("=" * 70)
    print("Phase 3: BEMT vs. Knight & Hefner experimental validation")
    print("=" * 70)
    print(df[["collective_deg", "CT_exp", "CT_bemt", "CP_exp", "CP_bemt",
              "FM_exp", "FM_bemt"]].to_string(index=False))
    print("-" * 70)
    print("Error metrics:")
    for k, v in metrics.items():
        print(f"  {k:10s} = {v:.6f}")
    print("-" * 70)

    plot_paths = make_plots(df)
    print("Plots written:")
    for p in plot_paths:
        print(f"  {p}")
    print("=" * 70)
    print("NOTE: agreement/disagreement discussion (brief Section 3.4) is "
          "engineering judgement for the report -- use the table, error "
          "metrics, and plots above to write it.")


if __name__ == "__main__":
    main()
