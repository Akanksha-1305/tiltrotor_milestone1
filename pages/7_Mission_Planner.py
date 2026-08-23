"""
pages/7_Mission_Planner.py

Interactive Mission Planner v1: build a mission segment by segment
(hover, climb, descent, cruise, loiter, payload pickup/drop) and run it
against the same feasibility checks (stall, Mach, power, fuel, reserve)
as the command-line missions/example_mission.py demo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_common import (
    inject_base_style, has_derived_design, derived_design_warning,
    load_derived_design, load_aircraft_config, load_mission_config,
    build_geometry_from_derived,
)

inject_base_style()

from src.mission import run_mission

st.title("Mission Planner v1")
st.caption(
    "Build a mission segment by segment and run it against the same "
    "BEMT-backed feasibility checks as missions/example_mission.py."
)

if not has_derived_design():
    derived_design_warning()
    st.stop()

derived = load_derived_design()
aircraft_cfg = load_aircraft_config()
mission_cfg = load_mission_config()
geometry = build_geometry_from_derived(derived)

if "segments" not in st.session_state:
    st.session_state.segments = []

with st.sidebar:
    st.header("Mission-level settings")
    initial_payload_kg = st.number_input("Initial payload, kg", 0.0, 3000.0, 300.0, 10.0)
    initial_fuel_kg = st.number_input(
        "Initial fuel, kg", 0.0, float(derived["mass_breakdown"]["fuel_mass_kg"]) * 1.5,
        float(derived["mass_breakdown"]["fuel_mass_kg"]), 10.0)
    reserve_fraction = st.slider("Reserve fuel fraction", 0.0, 0.5,
                                 float(mission_cfg["reserve_policy"]["reserve_fuel_fraction"]), 0.05)
    cruise_airspeed_m_s = st.slider("Cruise true airspeed, m/s", 10.0, 90.0,
                                    float(mission_cfg["cruise_assumptions"]["true_airspeed_m_s"]), 1.0)
    headwind_m_s = st.slider("Headwind, m/s (negative = tailwind)", -20.0, 20.0,
                             float(mission_cfg["wind"]["headwind_m_s"]), 1.0)

    st.divider()
    st.subheader("Quick-load examples")
    if st.button("Load feasible MEDEVAC example"):
        st.session_state.segments = [
            {"type": "hover", "label": "Takeoff hover (base)", "duration_s": 60.0, "altitude_m": 0.0},
            {"type": "climb", "label": "Climb to cruise altitude", "climb_rate_m_s": 4.0, "duration_s": 125.0},
            {"type": "cruise", "label": "Cruise to incident site", "range_km": 80.0},
            {"type": "descent", "label": "Descend to site", "climb_rate_m_s": 4.0, "duration_s": 125.0},
            {"type": "hover", "label": "Hover/land at site", "duration_s": 60.0},
            {"type": "payload_pickup", "label": "Pick up patient", "payload_delta_kg": 150.0},
            {"type": "hover", "label": "Takeoff hover (site)", "duration_s": 60.0},
            {"type": "climb", "label": "Climb to cruise altitude (return)", "climb_rate_m_s": 4.0, "duration_s": 125.0},
            {"type": "cruise", "label": "Cruise back to base", "range_km": 80.0},
            {"type": "descent", "label": "Descend to base", "climb_rate_m_s": 4.0, "duration_s": 125.0},
            {"type": "hover", "label": "Landing hover (base)", "duration_s": 60.0},
        ]
        st.rerun()
    if st.button("Load overloaded (infeasible) example"):
        st.session_state.segments = [
            {"type": "hover", "label": "Takeoff hover (overloaded)", "duration_s": 60.0, "altitude_m": 0.0},
        ]
        st.session_state._force_payload = 2300.0
        st.rerun()
    if st.button("Clear all segments"):
        st.session_state.segments = []
        st.rerun()

if "_force_payload" in st.session_state:
    initial_payload_kg = st.session_state._force_payload
    del st.session_state._force_payload

st.subheader("1. Build your mission")

with st.form("add_segment", clear_on_submit=True):
    cols = st.columns([2, 2, 2, 2, 2])
    seg_type = cols[0].selectbox(
        "Segment type",
        ["hover", "climb", "descent", "cruise", "loiter", "payload_pickup", "payload_drop"],
    )
    label = cols[1].text_input("Label", value=seg_type.replace("_", " ").title())
    duration_min = cols[2].number_input("Duration, min (if applicable)", 0.0, 300.0, 1.0, 0.5)
    climb_rate = cols[3].number_input("Climb/descent rate, m/s (if applicable)", 0.1, 30.0, 4.0, 0.5)
    extra = cols[4].number_input("Range km / payload delta kg (if applicable)", -3000.0, 3000.0, 0.0, 10.0)

    submitted = st.form_submit_button("➕ Add segment")
    if submitted:
        seg = {"type": seg_type, "label": label}
        if seg_type in ("hover", "loiter"):
            seg["duration_s"] = duration_min * 60.0
        elif seg_type in ("climb", "descent"):
            seg["climb_rate_m_s"] = climb_rate
            seg["duration_s"] = duration_min * 60.0
        elif seg_type == "cruise":
            if extra > 0:
                seg["range_km"] = extra
            else:
                seg["duration_s"] = duration_min * 60.0
        elif seg_type in ("payload_pickup", "payload_drop"):
            seg["payload_delta_kg"] = extra if seg_type == "payload_pickup" else -abs(extra)
        st.session_state.segments.append(seg)
        st.rerun()

if st.session_state.segments:
    seg_df = pd.DataFrame(st.session_state.segments)
    st.dataframe(seg_df, use_container_width=True)
    remove_idx = st.number_input(
        "Remove segment # (0-indexed)", 0, max(0, len(st.session_state.segments) - 1), 0)
    if st.button("🗑️ Remove selected segment"):
        st.session_state.segments.pop(int(remove_idx))
        st.rerun()
else:
    st.info("No segments yet — add some above, or load an example from the sidebar.")

st.divider()
st.subheader("2. Run the mission")

if st.button("▶️ Run mission", type="primary", disabled=not st.session_state.segments):
    n = mission_cfg["numerics"]
    with st.spinner("Running mission (time-stepping BEMT trim at every step)..."):
        log_rows, failure = run_mission(
            segments=st.session_state.segments, geometry=geometry,
            RPM_hover=derived["rpm_schedule"]["hover_rpm"],
            RPM_cruise=derived["rpm_schedule"]["cruise_rpm"],
            empty_mass_kg=derived["mass_breakdown"]["empty_mass_kg"],
            initial_fuel_kg=initial_fuel_kg, initial_payload_kg=initial_payload_kg,
            airfoil_config=aircraft_cfg["airfoil"],
            alpha_stall_deg=aircraft_cfg["stall_criterion"]["alpha_stall_deg"],
            mach_limit=aircraft_cfg["mach_limit"]["mach_max"],
            delta_isa_K=aircraft_cfg["atmosphere"]["delta_isa_K"],
            installed_power_sea_level_W=derived["power_estimate"]["installed_power_estimate_W"],
            drivetrain_efficiency=aircraft_cfg["power_and_drivetrain"]["drivetrain_efficiency"],
            sfc_kg_per_kWh=mission_cfg["propulsion"]["sfc_kg_per_kWh"],
            reserve_fuel_fraction=reserve_fraction,
            L_over_D=mission_cfg["cruise_assumptions"]["L_over_D"],
            cruise_airspeed_m_s=cruise_airspeed_m_s, headwind_m_s=headwind_m_s,
            dt_s=n["dt_s"], n_stations=n["n_stations"],
            hover_collective_bracket_deg=tuple(n["hover_collective_bracket_deg"]),
            cruise_collective_bracket_deg=tuple(n["cruise_collective_bracket_deg"]),
            hover_collective_limits_deg=tuple(mission_cfg["collective_limits"]["hover_deg_range"]),
            cruise_collective_limits_deg=tuple(mission_cfg["collective_limits"]["cruise_deg_range"]),
            drag_model="flat_plate",
            flat_plate_area_m2=mission_cfg["drag"]["flat_plate_area_m2"],
            use_v2_propulsion=True,
            critical_altitude_m=mission_cfg["propulsion"]["critical_altitude_m"],
        )

    df = pd.DataFrame(log_rows)

    if failure is None:
        st.success("MISSION COMPLETE — all segments feasible.")
    else:
        st.error(
            f"MISSION FAILED at segment **{failure['segment']}**, "
            f"t={failure['t_s']/60:.2f} min, "
            f"altitude={failure['altitude_m']:.0f} m, "
            f"gross weight={failure['gross_mass_kg']:.0f} kg — "
            f"**{failure['failed_constraint']}**"
        )
        if failure["power_required_W"] is not None:
            st.write(
                f"Power required: {failure['power_required_W']/1000:.1f} kW · "
                f"Power available: {failure['power_available_W']/1000:.1f} kW · "
                f"Margin: {failure['margin_W']/1000:.1f} kW"
            )

    if len(df) > 0:
        c1, c2, c3 = st.columns(3)
        c1.metric("Steps logged", len(df))
        c2.metric("Final time", f"{df['t_s'].iloc[-1]/60:.1f} min")
        c3.metric("Fuel remaining", f"{df['fuel_mass_kg'].iloc[-1]:.1f} kg")

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        t_min = df["t_s"] / 60.0

        axes[0, 0].plot(t_min, df["altitude_m"], color="tab:blue")
        axes[0, 0].set_xlabel("Time, min"); axes[0, 0].set_ylabel("Altitude, m")
        axes[0, 0].set_title("Altitude"); axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(t_min, df["gross_mass_kg"], color="tab:orange")
        axes[0, 1].set_xlabel("Time, min"); axes[0, 1].set_ylabel("Gross mass, kg")
        axes[0, 1].set_title("Gross mass"); axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(t_min, df["fuel_mass_kg"], color="tab:green")
        axes[1, 0].set_xlabel("Time, min"); axes[1, 0].set_ylabel("Fuel remaining, kg")
        axes[1, 0].set_title("Fuel remaining"); axes[1, 0].grid(True, alpha=0.3)

        power_req = pd.to_numeric(df["power_required_total_W"], errors="coerce") / 1000.0
        power_avail = pd.to_numeric(df["power_available_W"], errors="coerce") / 1000.0
        axes[1, 1].plot(t_min, power_req, label="Power required", color="tab:red")
        axes[1, 1].plot(t_min, power_avail, label="Power available", color="tab:gray", linestyle="--")
        axes[1, 1].set_xlabel("Time, min"); axes[1, 1].set_ylabel("Power, kW")
        axes[1, 1].set_title("Power required vs. available"); axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)

        with st.expander("Full step-by-step log"):
            st.dataframe(df, use_container_width=True)
            st.download_button("Download log as CSV", df.to_csv(index=False),
                              file_name="mission_log.csv", mime="text/csv")
