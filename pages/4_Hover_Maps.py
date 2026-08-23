"""
pages/4_Hover_Maps.py

Interactive version of studies/hover_maps.py: sweep collective at a
chosen altitude/temperature and see thrust/torque/power/AoA maps plus
the power- and stall-limited maximum hover gross weight, computed live.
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
from studies.hover_maps import sweep_condition, max_hover_gross_weight, G

st.title("Hover Performance Maps")
st.caption("Live version of studies/hover_maps.py.")

if not has_derived_design():
    derived_design_warning()
    st.stop()

derived = load_derived_design()
aircraft_cfg = load_aircraft_config()
geometry = build_geometry_from_derived(derived)
RPM_hover = derived["rpm_schedule"]["hover_rpm"]
Omega = RPM_hover * 2 * np.pi / 60.0
installed_power_W = derived["power_estimate"]["installed_power_estimate_W"]

with st.sidebar:
    st.header("Condition")
    altitude_m = st.slider("Altitude, m", 0.0, 6000.0, 0.0, 100.0)
    delta_isa_K = st.slider("ISA temperature offset, K", -20.0, 35.0, 0.0, 1.0)

    st.header("Collective sweep range")
    coll_lo, coll_hi = st.slider("Collective range, deg", 0.0, 40.0, (6.0, 30.0), 1.0)
    n_points = st.slider("Number of sweep points", 10, 40, 25, 5)

    st.header("Limits")
    alpha_stall_deg = st.slider("Stall AoA threshold, deg", 4.0, 20.0,
                                float(aircraft_cfg["stall_criterion"]["alpha_stall_deg"]), 0.5)
    mach_limit = st.slider("Mach limit", 0.5, 0.95,
                           float(aircraft_cfg["mach_limit"]["mach_max"]), 0.01)
    drivetrain_eff = st.slider("Drivetrain efficiency", 0.80, 1.0,
                               float(aircraft_cfg["power_and_drivetrain"]["drivetrain_efficiency"]), 0.01)

atmosphere = isa_atmosphere(altitude_m, delta_isa_K)
collective_sweep_deg = np.linspace(coll_lo, coll_hi, n_points)

# Monkey-patch-free re-implementation of the sweep with the UI-chosen range
# (studies.hover_maps.sweep_condition uses a module-level constant range,
# so we call the same per-point BEMT+limits logic here with our own range).
from src.bemt import solve_rotor_hover
from src.limits import evaluate_limits

T, Q, P, max_alpha_deg, feasible = [], [], [], [], []
for c_deg in collective_sweep_deg:
    result = solve_rotor_hover(
        geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
        collective_rad=np.deg2rad(c_deg), airfoil_config=aircraft_cfg["airfoil"],
        n_stations=aircraft_cfg["numerics"]["n_stations"],
    )
    report = evaluate_limits(result, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit)
    T.append(result.T); Q.append(result.Q); P.append(result.P)
    max_alpha_deg.append(np.rad2deg(report.stall_report.max_alpha_rad))
    feasible.append(report.feasible)

sweep = {"collective_deg": collective_sweep_deg, "T": np.array(T), "Q": np.array(Q),
        "P": np.array(P), "max_alpha_deg": np.array(max_alpha_deg), "feasible": np.array(feasible)}

max_W_kg, limiting = max_hover_gross_weight(sweep, installed_power_W, drivetrain_eff)

c1, c2, c3 = st.columns(3)
c1.metric("Air density", f"{atmosphere.rho:.4f} kg/m³")
c2.metric("Feasible points", f"{sweep['feasible'].sum()}/{len(collective_sweep_deg)}")
if max_W_kg is not None:
    c3.metric("Max hover gross weight", f"{max_W_kg:,.0f} kg", limiting)
else:
    c3.metric("Max hover gross weight", "N/A", limiting)

design_gross_kg = derived["mass_breakdown"]["gross_mass_kg"]
if max_W_kg is not None:
    if max_W_kg >= design_gross_kg:
        st.success(f"Design gross mass ({design_gross_kg:.0f} kg) is ACHIEVABLE at this condition.")
    else:
        st.warning(f"Design gross mass ({design_gross_kg:.0f} kg) EXCEEDS what this condition allows ({max_W_kg:.0f} kg).")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax_T, ax_Q, ax_P, ax_alpha = axes.flatten()

ax_T.plot(sweep["collective_deg"], sweep["T"]/1000, "o-", color="tab:blue")
ax_T.set_xlabel("Collective, deg"); ax_T.set_ylabel("Thrust per rotor, kN")
ax_T.set_title("Thrust vs. collective"); ax_T.grid(True, alpha=0.3)

ax_Q.plot(sweep["collective_deg"], sweep["Q"]/1000, "o-", color="tab:orange")
ax_Q.set_xlabel("Collective, deg"); ax_Q.set_ylabel("Torque per rotor, kN·m")
ax_Q.set_title("Torque vs. collective"); ax_Q.grid(True, alpha=0.3)

ax_P.plot(sweep["collective_deg"], sweep["P"]/1000, "o-", color="tab:red")
ax_P.axhline(installed_power_W/2000, color="gray", linestyle="--", label="installed power / 2 rotors")
ax_P.set_xlabel("Collective, deg"); ax_P.set_ylabel("Power per rotor, kW")
ax_P.set_title("Power vs. collective"); ax_P.legend(fontsize=8); ax_P.grid(True, alpha=0.3)

ax_alpha.plot(sweep["collective_deg"], sweep["max_alpha_deg"], "o-", color="tab:purple")
ax_alpha.axhline(alpha_stall_deg, color="red", linestyle="--", label="stall threshold")
ax_alpha.set_xlabel("Collective, deg"); ax_alpha.set_ylabel("Max blade AoA, deg")
ax_alpha.set_title("Max angle of attack vs. collective"); ax_alpha.legend(fontsize=8); ax_alpha.grid(True, alpha=0.3)

fig.tight_layout()
st.pyplot(fig)
