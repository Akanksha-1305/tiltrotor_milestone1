"""
pages/2_Design_Studies.py

Interactive design-variable studies: sweep solidity (via chord
scaling), taper ratio, or twist and watch thrust/power/thrust-per-power
trends update live. Reuses studies.study_utils.run_sweep so the
physics is identical to the Phase 4 command-line scripts.
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_common import inject_base_style, load_validation_rotor_config

inject_base_style()

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from studies.study_utils import run_sweep

st.title("Design-Variable Studies")
st.caption(
    "Live version of studies/solidity_study.py, taper_study.py, and "
    "twist_study.py — same underlying sweep/plot machinery."
)

defaults = load_validation_rotor_config()
geo_cfg = defaults["geometry"]

with st.sidebar:
    st.header("Baseline rotor")
    st.caption("Starting point for every sweep (validation-rotor baseline).")
    R = st.number_input("Radius R, m", 0.1, 10.0, float(geo_cfg["R"]), 0.01)
    root_cutout = st.number_input("Root cutout, m", 0.0, R - 0.01, float(geo_cfg["root_cutout"]), 0.01)
    B = st.slider("Blade count B", 1, 8, int(geo_cfg["B"]))
    base_chord = st.number_input("Baseline chord, m", 0.001, 2.0, float(geo_cfg["root_chord"]), 0.001)

    st.header("Operating point (held fixed across the sweep)")
    rpm = st.number_input("RPM", 10.0, 20000.0, float(defaults["operating_point"]["rpm"]), 10.0)
    collective_deg = st.slider("Collective, deg", -5.0, 30.0, 10.0, 0.5)

    n_stations = st.slider("Radial stations", 10, 50, 25, 5)

atmosphere = isa_atmosphere(0.0, 0.0)
Omega = rpm * 2 * np.pi / 60.0
collective_rad = np.deg2rad(collective_deg)
airfoil_config = {"model": "knight_hefner"}

study_type = st.radio("Study type", ["Solidity (chord scaling)", "Taper ratio", "Twist"], horizontal=True)

if study_type == "Solidity (chord scaling)":
    st.write("Chord is scaled by these factors, holding B and R fixed (rectangular blade).")
    scale_range = st.slider("Chord scale factor range", 0.3, 2.0, (0.6, 1.4), 0.05)
    n_points = st.slider("Number of sweep points", 3, 10, 5)
    factors = np.linspace(scale_range[0], scale_range[1], n_points)
    geometries = []
    variable_values = []
    for f in factors:
        c = base_chord * f
        g = RotorGeometry(R=R, root_cutout=root_cutout, B=B, root_chord=c, tip_chord=c,
                          twist_root_deg=0.0, twist_tip_deg=0.0)
        geometries.append(g)
        variable_values.append(g.solidity)
    var_name, var_units = "Solidity", ""

elif study_type == "Taper ratio":
    lo, hi = st.slider("Taper ratio range (tip/root chord)", 0.3, 2.0, (0.5, 1.5), 0.05)
    n_points = st.slider("Number of sweep points", 3, 10, 5)
    ratios = np.linspace(lo, hi, n_points)
    geometries = []
    variable_values = list(ratios)
    for ratio in ratios:
        g = RotorGeometry(R=R, root_cutout=root_cutout, B=B, root_chord=base_chord,
                          tip_chord=base_chord * ratio, twist_root_deg=0.0, twist_tip_deg=0.0)
        geometries.append(g)
    var_name, var_units = "Taper ratio (tip/root chord)", ""

else:  # Twist
    lo, hi = st.slider("Tip twist range, deg (root fixed at 0)", -30.0, 10.0, (-16.0, 0.0), 1.0)
    n_points = st.slider("Number of sweep points", 3, 10, 5)
    twist_values = np.linspace(lo, hi, n_points)
    geometries = []
    variable_values = list(twist_values)
    for tw in twist_values:
        g = RotorGeometry(R=R, root_cutout=root_cutout, B=B, root_chord=base_chord,
                          tip_chord=base_chord, twist_root_deg=0.0, twist_tip_deg=tw)
        geometries.append(g)
    var_name, var_units = "Blade tip twist (root fixed at 0)", "deg"

points = run_sweep(
    variable_values=variable_values, geometry_list=geometries,
    atmosphere_state=atmosphere, Omega=Omega, collective_rad=collective_rad,
    airfoil_config=airfoil_config, n_stations=n_stations,
)

x = [p.variable_value for p in points]
T = [p.T for p in points]
P = [p.P for p in points]
T_over_P = [p.T_over_P for p in points]
conv = [p.all_converged for p in points]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
xlabel = var_name if not var_units else f"{var_name}, {var_units}"

axes[0].plot(x, T, "o-", color="tab:blue")
axes[0].set_xlabel(xlabel); axes[0].set_ylabel("Thrust, N")
axes[0].set_title("Thrust"); axes[0].grid(True, alpha=0.3)

axes[1].plot(x, P, "o-", color="tab:orange")
axes[1].set_xlabel(xlabel); axes[1].set_ylabel("Power, W")
axes[1].set_title("Power"); axes[1].grid(True, alpha=0.3)

axes[2].plot(x, T_over_P, "o-", color="tab:green")
axes[2].set_xlabel(xlabel); axes[2].set_ylabel("Thrust / Power, N/W")
axes[2].set_title("Thrust-to-power ratio"); axes[2].grid(True, alpha=0.3)

fig.tight_layout()
st.pyplot(fig)

if not all(conv):
    st.warning("Some sweep points did not converge — check the table below.")

with st.expander("Sweep data table"):
    import pandas as pd
    df = pd.DataFrame({
        var_name: x, "Thrust [N]": T, "Power [W]": P,
        "Thrust/Power": T_over_P, "Converged": conv,
    })
    st.dataframe(df, use_container_width=True)

st.info(
    "⚠️ Every sweep above holds **collective fixed**, not thrust — "
    "trends here isolate the geometric variable's effect at a fixed "
    "pitch setting, not at constant thrust. See the project README "
    "for why this matters (e.g. the taper-ratio trend here should NOT "
    "be read as 'more taper is always better')."
)
