"""
performance.py

Coefficient-convention helpers for reporting rotor/propeller
performance. This module does NOT solve anything -- it only converts
already-computed dimensional quantities (T, P, Omega, etc.) between the
two coefficient conventions this project needs to report:

    1. HELICOPTER / ROTOR convention (already computed directly inside
       bemt.py's RotorAxialResult):
           CT = T / (rho * A * (Omega R)^2)
           CQ = Q / (rho * A * (Omega R)^2 * R)
           CP = P / (rho * A * (Omega R)^3)
       where A = pi R^2. This is the standard convention used for
       hover performance maps (brief Section 6.1, 6.2 use CT/CP in
       this rotor-based form).

    2. PROPELLER convention (used for the axial forward-flight /
       propeller assessment in brief Task 7, which explicitly asks for
       results "at several propeller advance ratios J"):
           n  = Omega / (2*pi)          rotations per second
           D  = 2*R                     propeller diameter
           J  = V / (n * D)             advance ratio
           CT_prop = T / (rho * n^2 * D^4)
           CP_prop = P / (rho * n^3 * D^5)
       This is the standard propeller-engineering convention (e.g.
       McCormick, "Aerodynamics of V/STOL and STOL Aircraft"; also the
       convention used in most propeller/proprotor test reports, which
       makes it the natural choice for the "comparable rotor
       benchmarking" task in brief Section 6.3).

Conversion between the two conventions (both derived from the same T, P,
Omega, R -- just different nondimensionalizing groups):
    CT_prop = CT_rotor * (pi^3 / 4)
    CP_prop = CP_rotor * (pi^4 / 4)
(These follow directly from substituting Omega = 2*pi*n and D = 2R into
both definitions and simplifying: CT_rotor = T/(rho*pi*R^2*(Omega*R)^2)
and CT_prop = T/(rho*n^2*D^4) with n=Omega/(2*pi), D=2*R; the algebra is
cross-checked numerically in the self-test at the bottom of this file.)
"""

import numpy as np


def advance_ratio(V_axial, Omega, R):
    """
    Propeller advance ratio J = V / (n * D), with n = Omega/(2*pi) and
    D = 2*R.

    Parameters
    ----------
    V_axial : float
        Freestream axial velocity, m/s.
    Omega : float
        Rotor rotational speed, rad/s.
    R : float
        Rotor radius, m.

    Returns
    -------
    J : float
    """
    n = Omega / (2.0 * np.pi)
    D = 2.0 * R
    if n <= 0.0 or D <= 0.0:
        raise ValueError("Omega and R must be positive to compute advance ratio")
    return V_axial / (n * D)


def rotor_to_propeller_coefficients(CT_rotor, CP_rotor):
    """
    Convert helicopter/rotor-convention CT, CP into propeller-convention
    CT_prop, CP_prop, using the fixed algebraic relationship between the
    two nondimensionalizations (see module docstring for derivation
    note). Avoids recomputing from dimensional T, P, Omega, R when the
    caller already has the rotor-convention coefficients (e.g. straight
    from a RotorAxialResult).

    Returns
    -------
    CT_prop, CP_prop : float
    """
    CT_prop = CT_rotor * (np.pi ** 3 / 4.0)
    CP_prop = CP_rotor * (np.pi ** 4 / 4.0)
    return CT_prop, CP_prop


def propeller_coefficients_from_dimensional(T, P, rho, Omega, R):
    """
    Compute propeller-convention CT_prop, CP_prop directly from
    dimensional thrust, power, density, rotational speed, and radius
    (bypassing the rotor-convention coefficients entirely). Useful when
    a caller wants to sanity-check the conversion function above against
    an independent calculation from first principles.

    Returns
    -------
    CT_prop, CP_prop : float
    """
    n = Omega / (2.0 * np.pi)
    D = 2.0 * R
    CT_prop = T / (rho * n ** 2 * D ** 4)
    CP_prop = P / (rho * n ** 3 * D ** 5)
    return CT_prop, CP_prop


def propulsive_efficiency_from_coefficients(CT_prop, CP_prop, J):
    """
    Classical propeller propulsive efficiency in terms of propeller
    coefficients: eta = CT_prop * J / CP_prop. This should match
    eta_propulsive = T*V/P computed directly in bemt.py -- provided as
    an independent cross-check, not a replacement (see self-test below).

    Returns
    -------
    eta : float
        NaN if CP_prop <= 0 (no meaningful efficiency to report).
    """
    if CP_prop <= 0.0:
        return float("nan")
    return CT_prop * J / CP_prop


if __name__ == "__main__":
    # Self-test: run the BEMT solver once in axial forward flight, then
    # verify all three ways of getting propeller coefficients/efficiency
    # agree with each other to numerical precision.
    from src.geometry import RotorGeometry
    from src.atmosphere import isa_atmosphere
    from src.bemt import solve_rotor_axial_flow

    geom = RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508)
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    V_axial = 10.0
    airfoil_cfg = {"model": "knight_hefner"}

    result = solve_rotor_axial_flow(geom, atm, Omega, np.deg2rad(12.0),
                                     airfoil_cfg, V_axial=V_axial, n_stations=30)

    J = advance_ratio(V_axial, Omega, geom.R)
    print(f"Advance ratio J = {J:.4f}")

    CT_prop_a, CP_prop_a = rotor_to_propeller_coefficients(result.CT, result.CP)
    CT_prop_b, CP_prop_b = propeller_coefficients_from_dimensional(
        result.T, result.P, atm.rho, Omega, geom.R)

    print(f"CT_prop (from rotor-convention conversion) = {CT_prop_a:.6f}")
    print(f"CT_prop (from first principles)             = {CT_prop_b:.6f}")
    print(f"CP_prop (from rotor-convention conversion) = {CP_prop_a:.6f}")
    print(f"CP_prop (from first principles)             = {CP_prop_b:.6f}")

    assert abs(CT_prop_a - CT_prop_b) < 1e-9, "CT_prop conversion mismatch"
    assert abs(CP_prop_a - CP_prop_b) < 1e-9, "CP_prop conversion mismatch"

    eta_from_coeffs = propulsive_efficiency_from_coefficients(CT_prop_a, CP_prop_a, J)
    print(f"eta (from propeller coefficients) = {eta_from_coeffs:.6f}")
    print(f"eta (from T*V/P, in bemt.py)       = {result.eta_propulsive:.6f}")
    assert abs(eta_from_coeffs - result.eta_propulsive) < 1e-9, \
        "Propulsive efficiency cross-check mismatch"

    print("\nAll propeller-coefficient conversions are self-consistent.")
