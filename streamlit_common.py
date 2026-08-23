"""
streamlit_common.py

Shared helpers for the Streamlit dashboard: sys.path setup so the app
can import the project's `src` and `studies` packages, cached config
loaders, and small formatting utilities used across multiple pages.

This module contains NO physics of its own -- it only wires the
dashboard UI to the existing, already-tested src/ and studies/ code.
"""

import os
import sys

import streamlit as st
import yaml

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
VALIDATION_ROTOR_PATH = os.path.join(CONFIG_DIR, "validation_rotor.yaml")
DESIGN_STUDY_PATH = os.path.join(CONFIG_DIR, "design_study.yaml")
AIRCRAFT_PATH = os.path.join(CONFIG_DIR, "aircraft.yaml")
AIRCRAFT_DERIVED_PATH = os.path.join(CONFIG_DIR, "aircraft_derived.yaml")
COMPARABLE_ROTORS_PATH = os.path.join(CONFIG_DIR, "comparable_rotors.yaml")
MISSION_PATH = os.path.join(CONFIG_DIR, "mission.yaml")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_validation_rotor_config():
    return load_yaml(VALIDATION_ROTOR_PATH)


def load_design_study_config():
    return load_yaml(DESIGN_STUDY_PATH)


def load_aircraft_config():
    return load_yaml(AIRCRAFT_PATH)


def load_mission_config():
    return load_yaml(MISSION_PATH)


def load_comparable_rotors_config():
    return load_yaml(COMPARABLE_ROTORS_PATH)


def has_derived_design():
    return os.path.exists(AIRCRAFT_DERIVED_PATH)


def load_derived_design():
    if not has_derived_design():
        return None
    return load_yaml(AIRCRAFT_DERIVED_PATH)


def derived_design_warning():
    """Show a consistent warning + regenerate button wherever a page
    depends on config/aircraft_derived.yaml (Phase 5 output)."""
    st.warning(
        "No aircraft design found yet (`config/aircraft_derived.yaml` "
        "is missing). Go to **Aircraft Design** and click **Run sizing** "
        "first, or run `python studies/rotor_design.py` from the "
        "command line."
    )


def build_geometry_from_derived(derived):
    from src.geometry import RotorGeometry
    g = derived["rotor_geometry"]
    return RotorGeometry(
        R=g["R_m"], root_cutout=g["root_cutout_m"], B=g["B"],
        root_chord=g["root_chord_m"], tip_chord=g["tip_chord_m"],
        twist_root_deg=g["twist_root_deg"], twist_tip_deg=g["twist_tip_deg"],
    )


def inject_base_style():
    st.set_page_config(
        page_title="Tiltrotor Milestone 1 Dashboard",
        page_icon="🚁",
        layout="wide",
    )
