"""
app.py

Streamlit dashboard -- Home page.

Run with:   streamlit run app.py
(from inside the tiltrotor_milestone1/ project root, after
`pip install -r requirements.txt`)

This dashboard is a thin UI layer over the existing src/ and studies/
code built for the Rotary-Wing Aerodynamics Milestone 1 project -- it
does not reimplement any physics, it only calls the same, already-
tested functions interactively.
"""

import streamlit as st

from streamlit_common import (
    inject_base_style, load_validation_rotor_config, load_aircraft_config,
    has_derived_design, load_derived_design,
)

inject_base_style()

st.title("🚁 Tiltrotor Milestone 1 — Interactive Dashboard")
st.caption(
    "Rotor Design and Mission-Planning Foundations · "
    "BEMT solver, design studies, aircraft sizing, performance maps, "
    "and Mission Planner v1 — all live, running the project's actual code."
)

st.markdown(
    """
This dashboard wraps the project's Python modules (`src/`, `studies/`)
in an interactive UI. Use the sidebar to navigate between pages:

| Page | What it does |
|---|---|
| **BEMT Explorer** | Run the core BEMT solver at any hover or axial-forward-flight point you choose, see thrust/power/coefficients and the blade-by-blade angle-of-attack, Cl, and inflow distribution |
| **Design Studies** | Sweep solidity, taper ratio, or twist and see thrust/power/efficiency trends update live |
| **Aircraft Design** | Adjust the Phase 5 sizing requirements (disk loading, blade count, taper, twist, gross mass...) and re-run the aircraft sizing + BEMT trim on the fly |
| **Hover Maps** | Collective sweep at any altitude/temperature, with hover-ceiling (power/stall-limited max gross weight) computed live |
| **Forward Flight** | Advance-ratio sweeps in propeller mode, propulsive efficiency, and a proposed cruise point |
| **Benchmarking** | Compare the current design against the real, cited XV-15 and V-22 data |
| **Mission Planner** | Build your own mission (hover/climb/cruise/descent/payload) segment by segment and run it against the same feasibility checks the brief requires |
| **Validation** | Upload real Knight & Hefner experimental data (if you have it) and see the BEMT-vs-experiment comparison |

Every number you see is computed here and now by the underlying BEMT
solver — nothing on this dashboard is pre-baked or hard-coded.
"""
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Validation rotor (Knight & Hefner)")
    try:
        vr = load_validation_rotor_config()
        geo = vr["geometry"]
        st.write(
            f"R = {geo['R']} m · B = {geo['B']} · "
            f"chord = {geo['root_chord']} m (rectangular)"
        )
        st.caption(
            "RPM and collective range are still PLACEHOLDER values — "
            "real Knight & Hefner test conditions and experimental data "
            "are still required (see the Validation page)."
        )
    except FileNotFoundError:
        st.error("config/validation_rotor.yaml not found.")

with col2:
    st.subheader("Aircraft design status")
    if has_derived_design():
        derived = load_derived_design()
        mb = derived["mass_breakdown"]
        hp = derived["hover_design_point"]
        st.success("Aircraft design found (config/aircraft_derived.yaml)")
        st.write(
            f"Gross mass = {mb['gross_mass_kg']:.0f} kg · "
            f"R = {derived['rotor_geometry']['R_m']:.2f} m · "
            f"FM = {hp['FM']:.3f} · "
            f"{'✅ feasible' if hp['feasible'] else '⚠️ infeasible'}"
        )
    else:
        st.warning(
            "No aircraft design yet. Go to **Aircraft Design** and "
            "click **Run sizing** to generate one."
        )

st.divider()
st.caption(
    "This is a coursework/notional aircraft — not a real, existing "
    "aircraft. Every assumption is tagged in the config files "
    "(`[ASSUMPTION]` / `[REFERENCE]` / `[CITED]`) and in the project "
    "README."
)
