"""
study_utils.py

Shared machinery for the Phase 4 design-variable studies
(solidity/blade-number, taper ratio, twist). Each study script builds a
list of RotorGeometry objects representing the swept parameter values,
then calls run_sweep() once and make_sweep_plots() once -- the sweep
loop and plotting code are written ONCE here, not copy-pasted into each
study script, per the brief's explicit instruction ("Do not manually
copy-paste code for each parameter value. Make the study scripts
reusable.").

All studies in this project use the SAME baseline operating point
(RPM, collective, atmosphere) taken from config/validation_rotor.yaml,
varying only ONE geometric parameter at a time and holding everything
else fixed -- this isolates the effect of that single variable, which
is what brief Section 4 asks for.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bemt import solve_rotor_hover


class SweepPoint:
    """One point of a design-variable sweep: the swept value plus the
    resulting rotor performance."""

    def __init__(self, variable_value, T, P, CT, CP, FM, all_converged):
        self.variable_value = variable_value
        self.T = T
        self.P = P
        self.CT = CT
        self.CP = CP
        self.FM = FM
        self.T_over_P = T / P if P > 0 else float("nan")
        self.all_converged = all_converged


def run_sweep(variable_values, geometry_list, atmosphere_state, Omega,
              collective_rad, airfoil_config, n_stations=30):
    """
    Run the hover BEMT solver once per (variable_value, geometry) pair,
    holding atmosphere/Omega/collective/airfoil fixed across the sweep.

    Parameters
    ----------
    variable_values : list
        The swept design-variable values (e.g. solidity, taper ratio,
        total twist in deg) -- used only as x-axis labels/values, not
        passed into the solver directly.
    geometry_list : list of src.geometry.RotorGeometry
        One geometry per variable_value, same length and order.
    atmosphere_state, Omega, collective_rad, airfoil_config, n_stations
        Held fixed across every run in the sweep (this is what isolates
        the effect of the single swept geometric variable).

    Returns
    -------
    list of SweepPoint, one per input value, in the same order.
    """
    if len(variable_values) != len(geometry_list):
        raise ValueError("variable_values and geometry_list must be the same length")

    points = []
    for value, geometry in zip(variable_values, geometry_list):
        result = solve_rotor_hover(
            geometry=geometry, atmosphere_state=atmosphere_state, Omega=Omega,
            collective_rad=collective_rad, airfoil_config=airfoil_config,
            n_stations=n_stations,
        )
        points.append(SweepPoint(
            variable_value=value, T=result.T, P=result.P, CT=result.CT,
            CP=result.CP, FM=result.FM, all_converged=result.all_converged,
        ))
    return points


def make_sweep_plots(points, variable_name, variable_units, study_name, plots_dir):
    """
    Produce the three plots the brief asks for, for any design-variable
    study: thrust vs. variable, power vs. variable, and thrust/power
    ratio vs. variable. Saved as PNGs under plots_dir, named after
    study_name.

    Parameters
    ----------
    points : list of SweepPoint (from run_sweep)
    variable_name : str
        Human-readable variable name for axis labels, e.g. "Solidity".
    variable_units : str
        Units string for axis labels, e.g. "" (dimensionless) or "deg".
    study_name : str
        Used to build output filenames, e.g. "solidity_study".
    plots_dir : str
        Directory to save PNGs into (created if it doesn't exist).

    Returns
    -------
    list of str : paths to the saved plot files.
    """
    os.makedirs(plots_dir, exist_ok=True)

    x = [p.variable_value for p in points]
    T = [p.T for p in points]
    P = [p.P for p in points]
    T_over_P = [p.T_over_P for p in points]

    xlabel = variable_name if not variable_units else f"{variable_name}, {variable_units}"
    plot_paths = []

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, T, "o-", color="tab:blue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Thrust, N")
    ax.set_title(f"Thrust vs. {variable_name.lower()}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(plots_dir, f"{study_name}_thrust.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, P, "o-", color="tab:orange")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Power, W")
    ax.set_title(f"Power vs. {variable_name.lower()}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(plots_dir, f"{study_name}_power.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, T_over_P, "o-", color="tab:green")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Thrust / Power, N/W")
    ax.set_title(f"Thrust-to-power ratio vs. {variable_name.lower()}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(plots_dir, f"{study_name}_thrust_over_power.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    plot_paths.append(path)

    return plot_paths


def print_sweep_table(points, variable_name):
    """Print a simple console table summarizing a sweep's results."""
    print(f"{variable_name:>12s} {'T [N]':>10s} {'P [W]':>10s} "
          f"{'T/P':>10s} {'CT':>10s} {'CP':>10s} {'FM':>8s} {'conv':>6s}")
    for p in points:
        print(f"{p.variable_value:12.4f} {p.T:10.3f} {p.P:10.2f} "
              f"{p.T_over_P:10.5f} {p.CT:10.6f} {p.CP:10.6f} {p.FM:8.4f} "
              f"{'OK' if p.all_converged else 'FAIL':>6s}")
