"""
test_phase5.py

Tests for studies/rotor_design.py: mass-breakdown closure, rotor sizing
formulas, and the BEMT trim/feasibility check for the derived design.

Run with:  pytest tests/test_phase5.py -v
"""

import os

import numpy as np
import pytest
import yaml

from src.atmosphere import isa_atmosphere
from src.geometry import RotorGeometry
from src.bemt import solve_rotor_hover
from src.limits import evaluate_limits
from studies.rotor_design import (
    derive_mass_breakdown, derive_rotor_sizing, find_trim_collective,
    AIRCRAFT_CONFIG_PATH, G, LB_FT2_TO_N_M2,
)


def _load_cfg():
    with open(AIRCRAFT_CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------- mass breakdown
def test_mass_breakdown_closes_exactly():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    total = mb["empty_mass_kg"] + mb["payload_kg"] + mb["fuel_mass_kg"]
    assert abs(total - mb["gross_mass_kg"]) < 1e-9


def test_mass_breakdown_positive_fuel():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    assert mb["fuel_mass_kg"] > 0.0


def test_mass_breakdown_rejects_negative_fuel():
    cfg = _load_cfg()
    cfg["mass_breakdown"]["payload_kg"] = cfg["mass_breakdown"]["gross_mass_kg"] * 2
    with pytest.raises(ValueError):
        derive_mass_breakdown(cfg)


# ------------------------------------------------------------- rotor sizing
def test_rotor_sizing_matches_disk_loading():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    W = mb["gross_mass_kg"] * G
    DL_N_m2 = cfg["rotor_design_targets"]["disk_loading_lb_ft2"] * LB_FT2_TO_N_M2
    A_per_rotor_expected = (W / DL_N_m2) / 2.0
    A_per_rotor_actual = np.pi * sizing["R_m"] ** 2
    assert abs(A_per_rotor_actual - A_per_rotor_expected) / A_per_rotor_expected < 1e-9


def test_rotor_sizing_hits_target_tip_mach():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    Omega = sizing["RPM_hover"] * 2 * np.pi / 60.0
    Vtip = Omega * sizing["R_m"]
    tip_mach = Vtip / atm.a
    target = cfg["rotor_design_targets"]["tip_mach_hover_target"]
    assert abs(tip_mach - target) < 1e-6


def test_rotor_sizing_taper_matches_config():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)
    ratio = sizing["tip_chord_m"] / sizing["root_chord_m"]
    assert abs(ratio - cfg["rotor_design_targets"]["taper_ratio"]) < 1e-9


def test_rotor_sizing_solidity_matches_geometry():
    # Cross-check: build a RotorGeometry from the derived sizing and
    # confirm its own .solidity property matches the design target
    # solidity used to size the chord in the first place.
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    geom = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
    )
    assert abs(geom.solidity - sizing["sigma_design"]) < 1e-9


# --------------------------------------------------------------- trim / BEMT
def test_trim_collective_reproduces_target_thrust():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    geom = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
    )
    Omega = sizing["RPM_hover"] * 2 * np.pi / 60.0
    n_stations = cfg["numerics"]["n_stations"]

    trim_deg = find_trim_collective(
        geometry=geom, atmosphere=atm, Omega=Omega,
        T_target=sizing["T_per_rotor_hover_N"],
        airfoil_config=cfg["airfoil"], n_stations=n_stations,
    )
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(trim_deg),
                                cfg["airfoil"], n_stations=n_stations)
    assert abs(result.T - sizing["T_per_rotor_hover_N"]) < 1.0  # within 1 N


def test_trim_collective_within_configured_bracket():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    geom = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
    )
    Omega = sizing["RPM_hover"] * 2 * np.pi / 60.0
    n_stations = cfg["numerics"]["n_stations"]
    trim_deg = find_trim_collective(
        geometry=geom, atmosphere=atm, Omega=Omega,
        T_target=sizing["T_per_rotor_hover_N"],
        airfoil_config=cfg["airfoil"], n_stations=n_stations,
    )
    bracket = cfg["operating_point"]["collective_deg_range"]
    assert bracket["start"] <= trim_deg <= bracket["stop"]


def test_design_hover_point_is_feasible():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)

    geom = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
    )
    Omega = sizing["RPM_hover"] * 2 * np.pi / 60.0
    n_stations = cfg["numerics"]["n_stations"]
    trim_deg = find_trim_collective(
        geometry=geom, atmosphere=atm, Omega=Omega,
        T_target=sizing["T_per_rotor_hover_N"],
        airfoil_config=cfg["airfoil"], n_stations=n_stations,
    )
    result = solve_rotor_hover(geom, atm, Omega, np.deg2rad(trim_deg),
                                cfg["airfoil"], n_stations=n_stations)
    report = evaluate_limits(result, alpha_stall_deg=cfg["stall_criterion"]["alpha_stall_deg"],
                             mach_limit=cfg["mach_limit"]["mach_max"])
    assert report.feasible


def test_find_trim_collective_raises_if_unbracketed():
    cfg = _load_cfg()
    mb = derive_mass_breakdown(cfg)
    atm = isa_atmosphere(cfg["atmosphere"]["altitude_m"], cfg["atmosphere"]["delta_isa_K"])
    sizing = derive_rotor_sizing(cfg, mb, atm)
    geom = RotorGeometry(
        R=sizing["R_m"], root_cutout=sizing["root_cutout_m"], B=sizing["B"],
        root_chord=sizing["root_chord_m"], tip_chord=sizing["tip_chord_m"],
        twist_root_deg=sizing["twist_root_deg"], twist_tip_deg=sizing["twist_tip_deg"],
    )
    Omega = sizing["RPM_hover"] * 2 * np.pi / 60.0
    with pytest.raises(RuntimeError):
        # Absurdly high thrust target -- no collective in the bracket
        # can produce it, so this must raise, not silently return junk.
        find_trim_collective(
            geometry=geom, atmosphere=atm, Omega=Omega,
            T_target=1e9, airfoil_config=cfg["airfoil"],
            n_stations=cfg["numerics"]["n_stations"],
            collective_bracket_deg=(2.0, 15.0),
        )


# ------------------------------------------------------- generated YAML file
def test_derived_yaml_is_plain_and_safe_loadable(tmp_path=None):
    # Regression test for the numpy-scalar-leak bug found while building
    # this phase: every value written to aircraft_derived.yaml must be a
    # native Python type, safe-loadable without !!python/object tags.
    import studies.rotor_design as rd
    original_path = rd.DERIVED_OUTPUT_PATH
    try:
        rd.DERIVED_OUTPUT_PATH = os.path.join(
            os.path.dirname(original_path), "_test_aircraft_derived.yaml")
        rd.main()
        with open(rd.DERIVED_OUTPUT_PATH) as f:
            raw_text = f.read()
        assert "!!python" not in raw_text, \
            "Derived YAML contains unsafe python-object tags (numpy leak)"
        # Must be loadable with the SAFE loader (no custom constructors).
        data = yaml.safe_load(raw_text)
        assert isinstance(data["hover_design_point"]["FM"], float)
        assert isinstance(data["rotor_geometry"]["R_m"], float)
    finally:
        if os.path.exists(rd.DERIVED_OUTPUT_PATH):
            os.remove(rd.DERIVED_OUTPUT_PATH)
        rd.DERIVED_OUTPUT_PATH = original_path
