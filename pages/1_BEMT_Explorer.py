"""
pages/1_BEMT_Explorer.py

Interactive single-operating-point BEMT solver: choose geometry,
atmosphere, RPM, collective, and axial velocity (0 = hover, >0 = climb
or axial forward flight), and see thrust/power/coefficients plus the
full blade-by-blade distribution (alpha, Cl, inflow angle) update live.
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_common import inject_base_style, load_validation_rotor_config

inject_base_style()

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_axial_flow
from src.limits import evaluate_limits

st.title("BEMT Explorer")
st.caption(
    "Runs `src.bemt.solve_rotor_axial_flow` directly. hover (V=0), "
    "climb/descent, and axial forward flight (propeller mode) are all "
    "the same solver -- only V_axial changes."
)

defaults = load_validation_rotor_config()

with st.sidebar:
    st.header("Geometry")
    R = st.number_input("Radius R, m", 0.1, 10.0, float(defaults["geometry"]["R"]), 0.01)
    root_cutout = st.number_input("Root cutout, m", 0.0, R - 0.01,
                                  float(defaults["geometry"]["root_cutout"]), 0.01)
    B = st.slider("Number of blades B", 1, 8, int(defaults["geometry"]["B"]))
    root_chord = st.number_input("Root chord, m", 0.001, 2.0,
                                 float(defaults["geometry"]["root_chord"]), 0.001)
    tip_chord = st.number_input("Tip chord, m", 0.001, 2.0,
                                float(defaults["geometry"]["tip_chord"]), 0.001)
    twist_root_deg = st.slider("Twist at root, deg", -30.0, 30.0, 0.0, 0.5)
    twist_tip_deg = st.slider("Twist at tip, deg", -60.0, 30.0, -8.0, 0.5)

    st.header("Operating point")
    rpm = st.number_input("RPM", 10.0, 20000.0, float(defaults["operating_point"]["rpm"]), 10.0)
    collective_deg = st.slider("Collective, deg", -10.0, 65.0, 8.0, 0.5)
    flight_mode = st.radio("Flight condition", ["Hover", "Climb / axial forward flight", "Descent"])
    if flight_mode == "Hover":
        V_axial = 0.0
    elif flight_mode == "Climb / axial forward flight":
        V_axial = st.slider("V_axial (climb or forward speed), m/s", 0.0, 150.0, 0.0, 1.0)
    else:
        V_axial = -st.slider("Descent rate, m/s", 0.0, 30.0, 0.0, 0.5)
        st.caption(
            "⚠️ Descent (negative V_axial) is documented as numerically "
            "unreliable for this simple actuator-disk BEMT model -- see "
            "README. Trim may not be found for many descent rates."
        )

    st.header("Atmosphere")
    altitude_m = st.number_input("Altitude, m", 0.0, 10000.0, 0.0, 100.0)
    delta_isa_K = st.slider("ISA temperature offset, K", -30.0, 40.0, 0.0, 1.0)

    st.header("Limits (for feasibility check)")
    alpha_stall_deg = st.slider("Stall AoA threshold, deg", 4.0, 20.0, 12.0, 0.5)
    mach_limit = st.slider("Tip Mach limit", 0.5, 0.95, 0.85, 0.01)

    n_stations = st.slider("Radial stations", 10, 60, 30, 5)

geometry = RotorGeometry(R=R, root_cutout=root_cutout, B=B, root_chord=root_chord,
                         tip_chord=tip_chord, twist_root_deg=twist_root_deg,
                         twist_tip_deg=twist_tip_deg)
atmosphere = isa_atmosphere(altitude_m, delta_isa_K)
Omega = rpm * 2 * np.pi / 60.0
airfoil_config = {"model": "knight_hefner"}

try:
    result = solve_rotor_axial_flow(
        geometry=geometry, atmosphere_state=atmosphere, Omega=Omega,
        collective_rad=np.deg2rad(collective_deg), airfoil_config=airfoil_config,
        V_axial=V_axial, n_stations=n_stations,
    )
except ValueError as e:
    st.error(f"Solver error: {e}")
    st.stop()

report = evaluate_limits(result, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Thrust (per rotor)", f"{result.T:,.1f} N")
c2.metric("Power (per rotor)", f"{result.P/1000:,.2f} kW")
c3.metric("Torque", f"{result.Q:,.2f} N·m")
c4.metric("CT", f"{result.CT:.5f}")
c5.metric("CP", f"{result.CP:.5f}")

c6, c7, c8, c9 = st.columns(4)
c6.metric("Figure of Merit", f"{result.FM:.3f}" if not np.isnan(result.FM) else "n/a")
c7.metric("Propulsive efficiency", f"{result.eta_propulsive:.3f}" if not np.isnan(result.eta_propulsive) else "n/a (hover)")
c8.metric("Tip Mach (hover)", f"{report.mach_report.tip_mach:.3f}")
c9.metric("Solidity", f"{geometry.solidity:.4f}")

if report.feasible:
    st.success(f"FEASIBLE — {report}".split("\n")[0])
else:
    st.error(f"INFEASIBLE — first violated constraint: {report.first_violated_constraint()}")

with st.expander("Full limits report", expanded=not report.feasible):
    st.text(str(report))

st.divider()
st.subheader("Blade-wise distributions")

r_hat = np.array([s.r_hat for s in result.stations])
alpha_deg = np.rad2deg([s.alpha for s in result.stations])
phi_deg = np.rad2deg([s.phi for s in result.stations])
Cl = np.array([s.Cl for s in result.stations])
Cd = np.array([s.Cd for s in result.stations])
dT = np.array([s.dT for s in result.stations])
converged = np.array([s.converged for s in result.stations])

fig, axes = plt.subplots(2, 2, figsize=(11, 7))

ax = axes[0, 0]
ax.plot(r_hat, alpha_deg, "o-", color="tab:blue")
ax.axhline(alpha_stall_deg, color="red", linestyle="--", label="stall threshold")
ax.axhline(-alpha_stall_deg, color="red", linestyle="--")
ax.set_xlabel("r / R"); ax.set_ylabel("Angle of attack, deg")
ax.set_title("Angle of attack distribution"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(r_hat, Cl, "o-", color="tab:green", label="Cl")
ax.plot(r_hat, Cd, "o-", color="tab:orange", label="Cd")
ax.set_xlabel("r / R"); ax.set_ylabel("Coefficient")
ax.set_title("Section Cl / Cd"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(r_hat, phi_deg, "o-", color="tab:purple")
ax.set_xlabel("r / R"); ax.set_ylabel("Inflow angle phi, deg")
ax.set_title("Inflow angle distribution"); ax.grid(True, alpha=0.3)

ax = axes[1, 1]
colors = np.where(converged, "tab:blue", "red")
ax.bar(r_hat, dT, width=0.02, color=colors)
ax.set_xlabel("r / R"); ax.set_ylabel("dT per station, N")
ax.set_title("Differential thrust (red = not converged)"); ax.grid(True, alpha=0.3)

fig.tight_layout()
st.pyplot(fig)

if not result.all_converged:
    n_bad = sum(1 for s in result.stations if not s.converged)
    st.warning(f"{n_bad}/{len(result.stations)} station(s) did not converge — treat this result with caution.")
