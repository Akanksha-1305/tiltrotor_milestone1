"""
pages/8_Validation.py

Upload real Knight & Hefner experimental data (if you have it) and see
the BEMT-vs-experiment comparison, error metrics, and plots computed
live. No data is fabricated here -- without an upload, this page shows
the DATA REQUIRED status and the exact CSV format needed.
"""

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from streamlit_common import inject_base_style, load_validation_rotor_config

inject_base_style()

from studies.validation import (
    REQUIRED_COLUMNS, run_bemt_at_experimental_points, compute_error_metrics,
)

st.title("Validation: BEMT vs. Knight & Hefner Experiment")
st.caption("Live version of studies/validation.py.")

st.warning(
    "**DATA REQUIRED**: this project does not include the real Knight & "
    "Hefner (1937) experimental data, and does not fabricate it. Upload "
    "a CSV with the format below to see a real comparison."
)

st.markdown(f"Required columns: `{', '.join(REQUIRED_COLUMNS)}`")
st.caption(
    "`CQ_exp` and `FM_exp` may be left blank — FM will be derived from "
    "CT_exp/CP_exp if missing, and this transformation will be reported."
)

uploaded = st.file_uploader("Upload experimental CSV", type=["csv"])

cfg = load_validation_rotor_config()
st.subheader("Current validation-rotor configuration")
op = cfg["operating_point"]
st.write(
    f"RPM = {op['rpm']} (placeholder) · "
    f"Collective range = [{op['collective_deg_range']['start']}, "
    f"{op['collective_deg_range']['stop']}] deg (placeholder) · "
    f"B = {cfg['geometry']['B']}"
)
st.caption(
    "⚠️ These are still PLACEHOLDER values (see config/validation_rotor.yaml). "
    "Real results require the real Knight & Hefner test RPM and collective range too."
)

if uploaded is None:
    st.info("No file uploaded yet — showing status only.")
    st.stop()

try:
    df_exp = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not parse CSV: {e}")
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_exp.columns]
if missing_cols:
    st.error(f"Uploaded CSV is missing required column(s): {missing_cols}")
    st.stop()
if df_exp.empty:
    st.error("Uploaded CSV has no data rows.")
    st.stop()

import numpy as np

if df_exp["FM_exp"].isna().any():
    mask = df_exp["FM_exp"].isna()
    derived_fm = (df_exp.loc[mask, "CT_exp"] ** 1.5
                 / (np.sqrt(2.0) * df_exp.loc[mask, "CP_exp"]))
    df_exp.loc[mask, "FM_exp"] = derived_fm
    st.info(f"Derived FM_exp for {mask.sum()} row(s) via "
           f"FM = CT_exp^1.5 / (sqrt(2)*CP_exp).")

df = run_bemt_at_experimental_points(df_exp, cfg)

if not df["bemt_converged"].all():
    st.warning(f"BEMT did not converge at {(~df['bemt_converged']).sum()} "
              f"of {len(df)} point(s).")

metrics = compute_error_metrics(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("CT RMSE", f"{metrics['CT_RMSE']:.5f}")
c2.metric("CT MAE", f"{metrics['CT_MAE']:.5f}")
c3.metric("CP RMSE", f"{metrics['CP_RMSE']:.5f}")
c4.metric("CP MAE", f"{metrics['CP_MAE']:.5f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

axes[0].plot(df["collective_deg"], df["CT_bemt"], "-", label="BEMT", color="tab:blue")
axes[0].plot(df["collective_deg"], df["CT_exp"], "o", label="Experiment", color="tab:red")
axes[0].set_xlabel("Collective, deg"); axes[0].set_ylabel("$C_T$")
axes[0].set_title("Thrust coefficient"); axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

axes[1].plot(df["collective_deg"], df["CP_bemt"], "-", label="BEMT", color="tab:blue")
axes[1].plot(df["collective_deg"], df["CP_exp"], "o", label="Experiment", color="tab:red")
axes[1].set_xlabel("Collective, deg"); axes[1].set_ylabel("$C_P$")
axes[1].set_title("Power coefficient"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

axes[2].plot(df["collective_deg"], df["FM_bemt"], "-", label="BEMT", color="tab:blue")
axes[2].plot(df["collective_deg"], df["FM_exp"], "o", label="Experiment", color="tab:red")
axes[2].set_xlabel("Collective, deg"); axes[2].set_ylabel("FM")
axes[2].set_title("Figure of Merit"); axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

fig.tight_layout()
st.pyplot(fig)

with st.expander("Full comparison table"):
    st.dataframe(df, use_container_width=True)
