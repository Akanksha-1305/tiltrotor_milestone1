"""
pages/5_Forward_Flight.py

Interactive version of studies/forward_flight_maps.py: pick advance
ratios and a collective range, see CT/CP/efficiency/AoA maps, and find
the best feasible cruise point live.
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_common import (
    inject_base_style, has_derived_design, derived_design_warning,
    load_derived_design, load_aircraft_config, build_geometry_from_derived,
)

inject_base_style()

from src.atmosphere import isa_atmosphere
from src.bemt import solve_rotor_axial_flow
from src.limits import evaluate_limits
from src.performance import rotor_to_propeller_coefficients

st.title("Axial Forward-Flight (Propeller Mode) Maps")
st.caption("Live version of studies/forward_flight_maps.py.")

if not has_derived_design():
    derived_design_warning()
    st.stop()

derived = load_derived_design()
aircraft_cfg = load_aircraft_config()
geometry = build_geometry_from_derived(derived)
RPM_cruise = derived["rpm_schedule"]["cruise_rpm"]
Omega = RPM_cruise * 2 * np.pi / 60.0
n = Omega / (2 * np.pi)
nD = n * (2 * geometry.R)

with st.sidebar:
    st.header("Advance ratios to sweep")
    J_values_str = st.text_input("Comma-separated J values", "0.5, 1.0, 1.5, 2.0, 2.5")
    try:
        J_values = [float(x.strip()) for x in J_values_str.split(",") if x.strip()]
    except ValueError:
        st.error("Could not parse J values — using defaults.")
        J_values = [0.5, 1.0, 1.5, 2.0, 2.5]

    st.header("Collective sweep range")
    coll_lo, coll_hi = st.slider("Collective range, deg", 0.0, 70.0, (10.0, 65.0), 1.0)
    n_points = st.slider("Number of sweep points", 10, 40, 25, 5)

    st.header("Limits")
    alpha_stall_deg = st.slider("Stall AoA threshold, deg", 4.0, 20.0,
                                float(aircraft_cfg["stall_criterion"]["alpha_stall_deg"]), 0.5)
    mach_limit = st.slider("Mach limit", 0.5, 0.95,
                           float(aircraft_cfg["mach_limit"]["mach_max"]), 0.01)

atmosphere = isa_atmosphere(aircraft_cfg["atmosphere"]["altitude_m"],
                            aircraft_cfg["atmosphere"]["delta_isa_K"])
collective_sweep_deg = np.linspace(coll_lo, coll_hi, n_points)

st.caption(f"At cruise RPM ({RPM_cruise:.1f}), nD = {nD:.2f} m/s, so the "
          f"J values above correspond to {', '.join(f'{J*nD:.0f} m/s' for J in J_values)}.")

all_sweeps = {}
best_overall = None

for J in J_values:
    V_axial = J * nD
    CT_prop_list, CP_prop_list, eta_list, max_alpha_list, feasible_list = [], [], [], [], []
    for c_deg in collective_sweep_deg:
        result = solve_rotor_axial_flow(
            geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
            collective_rad=np.deg2rad(c_deg), airfoil_config=aircraft_cfg["airfoil"],
            V_axial=V_axial, n_stations=aircraft_cfg["numerics"]["n_stations"],
        )
        report = evaluate_limits(result, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit)
        CT_prop, CP_prop = rotor_to_propeller_coefficients(result.CT, result.CP)
        CT_prop_list.append(CT_prop); CP_prop_list.append(CP_prop)
        eta_list.append(result.eta_propulsive)
        max_alpha_list.append(np.rad2deg(report.stall_report.max_alpha_rad))
        feasible_list.append(report.feasible and result.T > 0.0)

    sweep = {"J": J, "V_axial": V_axial, "collective_deg": collective_sweep_deg,
            "CT_prop": np.array(CT_prop_list), "CP_prop": np.array(CP_prop_list),
            "eta": np.array(eta_list), "max_alpha_deg": np.array(max_alpha_list),
            "feasible": np.array(feasible_list)}

    feasible_mask = sweep["feasible"]
    if feasible_mask.any():
        eta_feasible = sweep["eta"].copy()
        eta_feasible[~feasible_mask] = -np.inf
        i_best = int(np.argmax(eta_feasible))
        sweep["best_point"] = {"collective_deg": float(collective_sweep_deg[i_best]),
                               "eta": float(sweep["eta"][i_best])}
        if best_overall is None or sweep["best_point"]["eta"] > best_overall["eta"]:
            best_overall = {**sweep["best_point"], "J": J, "V_axial": V_axial}
    else:
        sweep["best_point"] = None

    all_sweeps[J] = sweep

if best_overall is not None:
    st.success(
        f"Proposed cruise point: J={best_overall['J']:.2f}, "
        f"V={best_overall['V_axial']:.1f} m/s ({best_overall['V_axial']*1.94384:.0f} kt), "
        f"collective={best_overall['collective_deg']:.1f} deg, "
        f"η={best_overall['eta']:.3f}"
    )
else:
    st.error("No feasible point found across the swept J range — widen the collective bracket.")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax_CT, ax_CP, ax_eta, ax_alpha = axes.flatten()

for J, sweep in all_sweeps.items():
    label = f"J={J:.2f}"
    ax_CT.plot(sweep["collective_deg"], sweep["CT_prop"], "o-", label=label, markersize=3)
    ax_CP.plot(sweep["collective_deg"], sweep["CP_prop"], "o-", label=label, markersize=3)
    eta_plot = np.where(sweep["eta"] > 0, sweep["eta"], np.nan)
    ax_eta.plot(sweep["collective_deg"], eta_plot, "o-", label=label, markersize=3)
    ax_alpha.plot(sweep["collective_deg"], sweep["max_alpha_deg"], "o-", label=label, markersize=3)

ax_CT.set_xlabel("Collective, deg"); ax_CT.set_ylabel("CT_prop")
ax_CT.set_title("Propeller thrust coefficient"); ax_CT.axhline(0, color="gray", linewidth=0.8)
ax_CT.legend(fontsize=7); ax_CT.grid(True, alpha=0.3)

ax_CP.set_xlabel("Collective, deg"); ax_CP.set_ylabel("CP_prop")
ax_CP.set_title("Propeller power coefficient"); ax_CP.legend(fontsize=7); ax_CP.grid(True, alpha=0.3)

ax_eta.set_xlabel("Collective, deg"); ax_eta.set_ylabel("Propulsive efficiency")
ax_eta.set_title("Propulsive efficiency"); ax_eta.set_ylim(0, 1)
ax_eta.legend(fontsize=7); ax_eta.grid(True, alpha=0.3)

ax_alpha.set_xlabel("Collective, deg"); ax_alpha.set_ylabel("Max blade AoA, deg")
ax_alpha.axhline(alpha_stall_deg, color="red", linestyle="--", label="stall threshold")
ax_alpha.set_title("Max angle of attack"); ax_alpha.legend(fontsize=7); ax_alpha.grid(True, alpha=0.3)

fig.tight_layout()
st.pyplot(fig)
