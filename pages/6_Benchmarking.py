"""
pages/6_Benchmarking.py

Live version of studies/rotor_benchmarking.py: compares the currently
saved aircraft design against the cited XV-15 and V-22 reference data
in config/comparable_rotors.yaml.
"""

import matplotlib.pyplot as plt
import streamlit as st

from streamlit_common import (
    inject_base_style, has_derived_design, derived_design_warning,
    load_derived_design, load_comparable_rotors_config,
)

inject_base_style()

from studies.rotor_benchmarking import our_design_metrics, xv15_metrics, v22_metrics

st.title("Comparable-Rotor Benchmarking")
st.caption(
    "Live version of studies/rotor_benchmarking.py. XV-15 and V-22 "
    "figures are real, cited values (see config/comparable_rotors.yaml) "
    "— not invented and not scaled to match this design."
)

if not has_derived_design():
    derived_design_warning()
    st.stop()

derived = load_derived_design()
comparable = load_comparable_rotors_config()

ours = our_design_metrics(derived)
xv15 = xv15_metrics(comparable)
v22 = v22_metrics(comparable)
rows = [ours, xv15, v22]

import pandas as pd
df = pd.DataFrame(rows)[["name", "R_m", "B", "solidity", "disk_loading_N_m2", "tip_mach", "FM", "eta_cruise"]]
df.columns = ["Design", "R [m]", "B", "σ", "Disk loading [N/m²]", "Tip Mach (hover)", "FM (hover)", "η (cruise)"]
st.dataframe(df, use_container_width=True, hide_index=True)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
names = [r["name"].split("(")[0].strip() for r in rows]
colors = ["tab:blue", "tab:orange", "tab:green"]

for ax, key, title, ylabel in [
    (axes[0], "disk_loading_N_m2", "Disk loading", "N/m²"),
    (axes[1], "tip_mach", "Hover tip Mach number", "Mach"),
    (axes[2], "FM", "Hover Figure of Merit", "FM"),
]:
    vals = [r[key] for r in rows]
    mask = [v is not None for v in vals]
    ax.bar([n for n, m in zip(names, mask) if m], [v for v, m in zip(vals, mask) if m],
          color=[c for c, m in zip(colors, mask) if m])
    ax.set_ylabel(ylabel); ax.set_title(title); ax.tick_params(axis="x", rotation=20)

fig.tight_layout()
st.pyplot(fig)

st.divider()
st.subheader("Discussion")
st.markdown(
    f"""
- **Radius**: our design (R={ours['R_m']:.2f} m) is nearly identical to the
  XV-15 (R={xv15['R_m']:.2f} m) — a {abs(ours['R_m']-xv15['R_m'])/xv15['R_m']:.1%}
  difference, making it the most size-matched comparison here. The V-22
  (R={v22['R_m']:.2f} m) is {v22['R_m']/ours['R_m']:.2f}x larger — a
  scaling-trend check, not a like-for-like comparison.
- **Solidity**: ours (σ={ours['solidity']:.3f}) vs. XV-15's cited
  σ={xv15['solidity']:.3f} — ratio {ours['solidity']/xv15['solidity']:.2f}x.
- **Hover tip Mach**: ours={ours['tip_mach']:.3f} vs. XV-15={xv15['tip_mach']:.3f}
  vs. V-22={v22['tip_mach']:.3f}.
- **Figure of Merit**: ours={ours['FM']:.3f} vs. V-22's cited isolated-rotor
  test FM={v22['FM']:.3f} (or its baseline flight-blade FM={v22.get('FM_baseline'):.3f}).
"""
)
st.caption(
    "V-22 solidity is intentionally left blank — the only available "
    "spec-sheet figure was ambiguous between two ~3x-different "
    "interpretations, so it was not derived. See config/comparable_rotors.yaml."
)
