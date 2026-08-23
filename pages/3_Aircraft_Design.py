"""
pages/3_Aircraft_Design.py

Interactive version of studies/rotor_design.py: adjust the mass/
sizing/rotor-design requirements and re-run the sizing + BEMT trim
live. Optionally save the result to config/aircraft_derived.yaml so
the other pages (Hover Maps, Forward Flight, Benchmarking, Mission
Planner) can use it.
"""

import numpy as np
import streamlit as st
import yaml

from streamlit_common import (
    inject_base_style, load_aircraft_config, AIRCRAFT_DERIVED_PATH,
    has_derived_design, load_derived_design,
)

inject_base_style()

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover
from src.limits import evaluate_limits
from studies.rotor_design import (
    derive_mass_breakdown, derive_rotor_sizing, find_trim_collective, G,
)

st.title("Aircraft Design (Phase 5 sizing)")
st.caption(
    "Live version of studies/rotor_design.py. Change the requirements "
    "in the sidebar and the aircraft is re-sized and re-trimmed "
    "immediately using the same BEMT solver as everywhere else."
)

base_cfg = load_aircraft_config()

with st.sidebar:
    st.header("Mission / mass")
    gross_mass_kg = st.slider("Gross mass, kg", 1000.0, 15000.0,
                              float(base_cfg["mass_breakdown"]["gross_mass_kg"]), 100.0)
    empty_mass_fraction = st.slider("Empty mass fraction", 0.3, 0.8,
                                    float(base_cfg["mass_breakdown"]["empty_mass_fraction"]), 0.01)
    payload_kg = st.slider("Payload, kg", 0.0, 2000.0,
                           float(base_cfg["mass_breakdown"]["payload_kg"]), 10.0)

    st.header("Rotor design targets")
    B = st.slider("Blades per rotor", 2, 6, int(base_cfg["rotor_design_targets"]["B"]))
    disk_loading_lb_ft2 = st.slider("Disk loading, lb/ft²", 3.0, 30.0,
                                    float(base_cfg["rotor_design_targets"]["disk_loading_lb_ft2"]), 0.5)
    tip_mach_target = st.slider("Hover tip Mach target", 0.3, 0.85,
                                float(base_cfg["rotor_design_targets"]["tip_mach_hover_target"]), 0.01)
    CT_over_sigma = st.slider("CT/σ target", 0.05, 0.20,
                              float(base_cfg["rotor_design_targets"]["CT_over_sigma_target"]), 0.005)
    taper_ratio = st.slider("Taper ratio", 0.4, 1.6,
                            float(base_cfg["rotor_design_targets"]["taper_ratio"]), 0.05)
    twist_tip_deg = st.slider("Tip twist, deg (root=0)", -30.0, 5.0,
                              float(base_cfg["rotor_design_targets"]["twist_tip_deg"]), 1.0)
    root_cutout_fraction = st.slider("Root cutout fraction of R", 0.05, 0.30,
                                     float(base_cfg["rotor_design_targets"]["root_cutout_fraction"]), 0.01)
    cruise_rpm_fraction = st.slider("Cruise RPM fraction of hover RPM", 0.5, 1.0,
                                    float(base_cfg["rotor_design_targets"]["cruise_rpm_fraction"]), 0.05)

    st.header("Limits")
    alpha_stall_deg = st.slider("Stall AoA threshold, deg", 4.0, 20.0,
                                float(base_cfg["stall_criterion"]["alpha_stall_deg"]), 0.5)
    mach_limit = st.slider("Mach limit", 0.5, 0.95,
                           float(base_cfg["mach_limit"]["mach_max"]), 0.01)

# Build a working config dict with the sidebar overrides applied.
cfg = {
    "mass_breakdown": {
        "gross_mass_kg": gross_mass_kg,
        "empty_mass_fraction": empty_mass_fraction,
        "payload_kg": payload_kg,
    },
    "rotor_design_targets": {
        "B": B, "disk_loading_lb_ft2": disk_loading_lb_ft2,
        "tip_mach_hover_target": tip_mach_target,
        "cruise_rpm_fraction": cruise_rpm_fraction,
        "CT_over_sigma_target": CT_over_sigma, "taper_ratio": taper_ratio,
        "twist_tip_deg": twist_tip_deg, "root_cutout_fraction": root_cutout_fraction,
    },
    "atmosphere": base_cfg["atmosphere"],
    "airfoil": base_cfg["airfoil"],
    "numerics": base_cfg["numerics"],
}

try:
    mass_breakdown = derive_mass_breakdown(cfg)
except ValueError as e:
    st.error(str(e))
    st.stop()

atmosphere = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
sizing = derive_rotor_sizing(cfg, mass_breakdown, atmosphere)

geometry = RotorGeometry(
    R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
    root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
    twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
)
Omega_hover = sizing["RPM_hover"] * 2 * np.pi / 60.0

col_mass, col_rotor = st.columns(2)
with col_mass:
    st.subheader("Mass breakdown")
    st.write(f"Empty mass: **{mass_breakdown['empty_mass_kg']:.0f} kg**")
    st.write(f"Payload: **{mass_breakdown['payload_kg']:.0f} kg**")
    st.write(f"Fuel: **{mass_breakdown['fuel_mass_kg']:.0f} kg**")
    if mass_breakdown["fuel_mass_kg"] < 0:
        st.error("Negative fuel mass — reduce payload/empty fraction or raise gross mass.")

with col_rotor:
    st.subheader("Rotor sizing")
    st.write(f"Radius R: **{sizing['R_m']:.3f} m**")
    st.write(f"Root chord / Tip chord: **{sizing['root_chord_m']:.3f} / {sizing['tip_chord_m']:.3f} m**")
    st.write(f"RPM hover / cruise: **{sizing['RPM_hover']:.1f} / {sizing['RPM_cruise']:.1f}**")
    st.write(f"Solidity σ: **{sizing['sigma_design']:.4f}**")

st.divider()
st.subheader("BEMT trim at design hover thrust")

try:
    trim_collective_deg = find_trim_collective(
        geometry=geometry, atmosphere=atmosphere, Omega=Omega_hover,
        T_target=sizing["T_per_rotor_hover_N"], airfoil_config=cfg["airfoil"],
        n_stations=cfg["numerics"]["n_stations"],
    )
except RuntimeError as e:
    st.error(f"No trim collective found: {e}")
    st.stop()

trim_result = solve_rotor_hover(
    geometry=geometry, atmosphere_state=atmosphere, Omega=Omega_hover,
    collective_rad=np.deg2rad(trim_collective_deg), airfoil_config=cfg["airfoil"],
    n_stations=cfg["numerics"]["n_stations"],
)
report = evaluate_limits(trim_result, alpha_stall_deg=alpha_stall_deg, mach_limit=mach_limit)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trim collective", f"{trim_collective_deg:.2f} deg")
c2.metric("Thrust achieved", f"{trim_result.T:,.0f} N")
c3.metric("Power required", f"{trim_result.P/1000:.1f} kW")
c4.metric("Figure of Merit", f"{trim_result.FM:.3f}")
c5.metric("Tip Mach", f"{report.mach_report.tip_mach:.3f}")

if report.feasible:
    st.success("Design hover point is FEASIBLE.")
else:
    st.error(f"Design hover point is INFEASIBLE — {report.first_violated_constraint()}")

with st.expander("Full limits report"):
    st.text(str(report))

st.divider()
st.subheader("Save this design")
st.caption(
    "Writes config/aircraft_derived.yaml, which the Hover Maps, "
    "Forward Flight, Benchmarking, and Mission Planner pages all read."
)

if st.button("💾 Save as the active aircraft design", type="primary"):
    hover_shaft_power_per_rotor_W = trim_result.P
    hover_shaft_power_total_W = 2.0 * hover_shaft_power_per_rotor_W
    drivetrain_eff = base_cfg["power_and_drivetrain"]["drivetrain_efficiency"]
    margin = base_cfg["power_and_drivetrain"]["installed_power_margin"]
    hover_input_power_total_W = hover_shaft_power_total_W / drivetrain_eff
    installed_power_estimate_W = hover_input_power_total_W * margin

    derived = {
        "_GENERATED_BY": "pages/3_Aircraft_Design.py (Streamlit) -- do not hand-edit",
        "mass_breakdown": {k: float(v) for k, v in mass_breakdown.items()},
        "rotor_geometry": {
            "R_m": sizing["R_m"], "root_cutout_m": sizing["root_cutout_m"],
            "B": sizing["B"], "root_chord_m": sizing["root_chord_m"],
            "tip_chord_m": sizing["tip_chord_m"], "taper_ratio": sizing["taper_ratio"],
            "twist_root_deg": sizing["twist_root_deg"], "twist_tip_deg": sizing["twist_tip_deg"],
            "solidity": sizing["sigma_design"],
        },
        "rpm_schedule": {"hover_rpm": sizing["RPM_hover"], "cruise_rpm": sizing["RPM_cruise"]},
        "hover_design_point": {
            "trim_collective_deg": float(trim_collective_deg),
            "thrust_per_rotor_N": float(trim_result.T),
            "power_per_rotor_W": float(trim_result.P),
            "CT": float(trim_result.CT), "CP": float(trim_result.CP), "FM": float(trim_result.FM),
            "feasible": bool(report.feasible),
            "max_alpha_deg": float(np.rad2deg(report.stall_report.max_alpha_rad)),
            "tip_mach": float(report.mach_report.tip_mach),
        },
        "power_estimate": {
            "hover_shaft_power_total_W": float(hover_shaft_power_total_W),
            "hover_input_power_total_W": float(hover_input_power_total_W),
            "installed_power_estimate_W": float(installed_power_estimate_W),
        },
    }
    with open(AIRCRAFT_DERIVED_PATH, "w") as f:
        yaml.dump(derived, f, sort_keys=False, default_flow_style=False)
    st.success(f"Saved to {AIRCRAFT_DERIVED_PATH}. Other pages will now use this design.")
    st.rerun()

if has_derived_design():
    st.caption("Currently saved design:")
    st.json(load_derived_design(), expanded=False)
