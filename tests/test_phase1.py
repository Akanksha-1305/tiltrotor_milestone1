"""
test_phase1.py

Basic tests for the Phase 1 (hover-only) modules: atmosphere, geometry,
airfoil, Prandtl tip loss, and the BEMT solver's convergence / physical
sanity (positive thrust and power in hover).

Run with:  pytest tests/test_phase1.py -v
"""

import numpy as np
import pytest

from src.atmosphere import isa_atmosphere, RHO0
from src.geometry import RotorGeometry
from src.airfoil import knight_hefner_cl_cd, get_cl_cd
from src.losses import prandtl_tip_loss, F_MIN
from src.bemt import solve_rotor_hover


# ---------------------------------------------------------------- atmosphere
def test_atmosphere_sea_level_matches_isa_rho0():
    state = isa_atmosphere(altitude_m=0.0, delta_isa_K=0.0)
    assert abs(state.rho - RHO0) < 1e-3


def test_atmosphere_density_decreases_with_altitude():
    sea_level = isa_atmosphere(0.0, 0.0)
    alt_3000 = isa_atmosphere(3000.0, 0.0)
    assert alt_3000.rho < sea_level.rho


def test_atmosphere_rejects_altitude_above_troposphere():
    with pytest.raises(NotImplementedError):
        isa_atmosphere(20000.0, 0.0)


def test_atmosphere_rejects_negative_altitude():
    with pytest.raises(ValueError):
        isa_atmosphere(-100.0, 0.0)


# ------------------------------------------------------------------ geometry
def _validation_geometry():
    return RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508,
                          twist_root_deg=0.0, twist_tip_deg=0.0)


def test_geometry_radial_stations_span_active_blade():
    geom = _validation_geometry()
    r, dr, r_hat = geom.radial_stations(20)
    assert abs(dr.sum() - (geom.R - geom.root_cutout)) < 1e-9
    assert r.min() > geom.root_cutout
    assert r.max() < geom.R  # midpoint convention: never exactly at tip


def test_geometry_constant_chord_rectangular_blade():
    geom = _validation_geometry()
    r, dr, r_hat = geom.radial_stations(10)
    chord = geom.chord(r)
    assert np.allclose(chord, 0.0508)
    assert abs(geom.taper_ratio - 1.0) < 1e-9


def test_geometry_rejects_invalid_radius():
    with pytest.raises(ValueError):
        RotorGeometry(R=0.1, root_cutout=0.2, B=2,
                      root_chord=0.05, tip_chord=0.05)


# ------------------------------------------------------------------- airfoil
def test_airfoil_knight_hefner_zero_at_zero_alpha():
    Cl, Cd = knight_hefner_cl_cd(0.0)
    assert abs(Cl) < 1e-9
    assert abs(Cd - 0.0113) < 1e-9


def test_airfoil_dispatch_matches_direct_call():
    alpha = np.deg2rad(6.0)
    Cl_direct, Cd_direct = knight_hefner_cl_cd(alpha)
    Cl_dispatch, Cd_dispatch = get_cl_cd(alpha, {"model": "knight_hefner"})
    assert abs(Cl_direct - Cl_dispatch) < 1e-12
    assert abs(Cd_direct - Cd_dispatch) < 1e-12


def test_airfoil_unknown_model_raises():
    with pytest.raises(ValueError):
        get_cl_cd(0.1, {"model": "not_a_real_model"})


# -------------------------------------------------------------- Prandtl loss
def test_prandtl_factor_bounded_between_min_and_one():
    phi = np.deg2rad(6.0)
    for r_hat in [0.2, 0.5, 0.9, 0.999]:
        F = prandtl_tip_loss(r_hat, phi, B=2)
        assert F_MIN <= F <= 1.0


def test_prandtl_factor_decreases_toward_tip():
    phi = np.deg2rad(6.0)
    F_mid = prandtl_tip_loss(0.5, phi, B=2)
    F_tip = prandtl_tip_loss(0.99, phi, B=2)
    assert F_tip < F_mid


def test_prandtl_rejects_invalid_r_hat():
    with pytest.raises(ValueError):
        prandtl_tip_loss(0.0, np.deg2rad(5.0), B=2)
    with pytest.raises(ValueError):
        prandtl_tip_loss(1.5, np.deg2rad(5.0), B=2)


# ---------------------------------------------------------------------- bemt
def test_bemt_hover_positive_thrust_and_power_at_positive_collective():
    geom = _validation_geometry()
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0  # placeholder RPM, see config file note
    result = solve_rotor_hover(
        geometry=geom, atmosphere_state=atm, Omega=Omega,
        collective_rad=np.deg2rad(8.0),
        airfoil_config={"model": "knight_hefner"}, n_stations=25,
    )
    assert result.T > 0.0
    assert result.P > 0.0
    assert result.CT > 0.0
    assert result.CP > 0.0
    assert result.all_converged


def test_bemt_hover_zero_collective_gives_near_zero_thrust():
    # With this untwisted, symmetric-lift-curve linear model, zero
    # collective should give ~zero net thrust (alpha ~ 0 everywhere,
    # since induced inflow is also then ~0).
    geom = _validation_geometry()
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    result = solve_rotor_hover(
        geometry=geom, atmosphere_state=atm, Omega=Omega,
        collective_rad=0.0,
        airfoil_config={"model": "knight_hefner"}, n_stations=25,
    )
    assert abs(result.T) < 1.0  # near zero, not exactly zero due to numerics


def test_bemt_thrust_increases_with_collective():
    geom = _validation_geometry()
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    airfoil_cfg = {"model": "knight_hefner"}

    result_low = solve_rotor_hover(geom, atm, Omega, np.deg2rad(4.0),
                                    airfoil_cfg, n_stations=25)
    result_high = solve_rotor_hover(geom, atm, Omega, np.deg2rad(10.0),
                                     airfoil_cfg, n_stations=25)
    assert result_high.T > result_low.T


def test_bemt_rejects_nonpositive_omega():
    geom = _validation_geometry()
    atm = isa_atmosphere(0.0, 0.0)
    with pytest.raises(ValueError):
        solve_rotor_hover(geom, atm, Omega=0.0, collective_rad=0.1,
                          airfoil_config={"model": "knight_hefner"})
