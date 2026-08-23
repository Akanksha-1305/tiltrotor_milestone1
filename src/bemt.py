"""
bemt.py

Core Blade Element Momentum Theory (BEMT) solver.

SCOPE (Phase 1 + Phase 2): AXISYMMETRIC AXIAL FLOW ONLY. This covers:
    - hover                      (V_axial = 0)
    - vertical climb/descent     (V_axial = climb speed, +up / -down)
    - axial forward flight       (V_axial = forward speed, propeller
                                   mode, rotor axis aligned with the
                                   freestream -- exactly the case the
                                   brief's Task 7 describes)

All three are the SAME physics: a uniform axial approach velocity
V_axial through the disk, with no azimuthal variation of inflow (the
disk sees the same conditions at every blade azimuth angle). This is
why one solver handles all three regimes -- only the value of V_axial
changes. EDGEWISE forward flight (helicopter mode, rotor axis
perpendicular to the freestream) is NOT implemented -- that requires
azimuthal blade-element loops and is outside this project's scope per
the brief (Task 7 explicitly specifies "rotor axis aligned with the
freestream"). The per-station function signatures are kept azimuth-
angle-free but structured so an azimuthal loop could be added around
solve_station_inflow() later without changing its internals, per the
brief's "architecture should support azimuthal blade-element
calculations if needed."

Physical model at each radial station r
-----------------------------------------
    Ut      = Omega * r                     tangential velocity
    Up      = V_axial + vi                  axial velocity through disk
    phi     = atan2(Up, Ut)                 inflow angle
    theta   = collective + twist(r)         total local blade pitch
    alpha   = theta - phi                   section angle of attack
    Cl, Cd  = airfoil.get_cl_cd(alpha, ...)
    U       = sqrt(Ut^2 + Up^2)             resultant velocity at section
    F       = losses.prandtl_tip_loss(...)  tip-loss factor (coupled to phi)

Blade-element differential thrust and torque (summed over B blades):
    dT_BE = B * 0.5 * rho * U^2 * c * (Cl*cos(phi) - Cd*sin(phi)) * dr
    dQ_BE = B * 0.5 * rho * U^2 * c * (Cl*sin(phi) + Cd*cos(phi)) * r * dr

Annular momentum-theory differential thrust, GENERAL axial case (with
tip loss):
    dT_mom = 4 * pi * r * rho * F * (V_axial + vi) * vi * dr
           = 4 * pi * r * rho * F * Up * vi * dr
This is the standard actuator-disk axial-momentum result: the thrust
equals mass flow rate through the disk (rho * A_annulus * Up) times the
velocity change imparted (2*vi far downstream -> vi at the disk itself,
by the standard momentum-theory argument). In HOVER, V_axial = 0 so
Up = vi and this reduces to dT_mom = 4*pi*r*rho*F*vi^2*dr, which is the
Phase 1 formula -- Phase 1 is therefore just a special case of this more
general Phase 2 formula, not a separate code path.

NOTE ON DESCENT (V_axial < 0): the actuator-disk momentum theory used
here becomes physically invalid in the "vortex ring state" / turbulent
wake state that occurs for moderate rates of descent (roughly
-2 < V_axial/vi_hover < 0). This solver does NOT detect or special-case
that regime -- if a negative V_axial is passed, the numbers returned may
not be physically meaningful. This is a documented LIMITATION, not
silently patched over; see README "Known limitations".

Iterative induced-velocity solution
--------------------------------------
Unchanged from Phase 1: at each station, phi is found by requiring
dT_BE(phi) = dT_mom(phi), solved with a bracketed root-finder
(scipy.optimize.brentq), with F evaluated at the trial phi on every
residual call (self-consistent tip-loss coupling), and a relaxed
fixed-point fallback on vi if bracketing fails. Convergence status is
never silently discarded.
"""

import numpy as np
from scipy.optimize import brentq

from src import airfoil as airfoil_mod
from src import losses as losses_mod

# ---- Numerical solver defaults ----------------------------------------
PHI_LOWER_BOUND = 1e-5          # rad, avoid exactly phi = 0
PHI_UPPER_BOUND = np.deg2rad(60.0)  # rad, generous upper bound for inflow angle
BRACKET_SEARCH_POINTS = 40      # points scanned to find a sign change
FIXED_POINT_MAX_ITER = 200
FIXED_POINT_TOL = 1e-8
FIXED_POINT_RELAXATION = 0.5    # under-relaxation factor for the fallback


class StationResult:
    """Container for one radial station's converged BEMT solution."""

    def __init__(self, r, dr, r_hat, chord, theta, phi, alpha, Cl, Cd,
                 F, U, vi, dT, dQ, converged, solver_used, iterations):
        self.r = r
        self.dr = dr
        self.r_hat = r_hat
        self.chord = chord
        self.theta = theta
        self.phi = phi
        self.alpha = alpha
        self.Cl = Cl
        self.Cd = Cd
        self.F = F
        self.U = U
        self.vi = vi
        self.dT = dT
        self.dQ = dQ
        self.converged = converged
        self.solver_used = solver_used
        self.iterations = iterations


def _blade_element_thrust(phi, Ut, V_axial, r, dr, chord, theta,
                           rho, B, airfoil_config):
    """
    Given a trial inflow angle phi, compute the blade-element
    differential thrust dT_BE and the section alpha/Cl/Cd/U used to get
    it. V_axial is the freestream axial velocity through the disk
    (0 in hover, +climb/+forward speed, -descent).
    """
    Up = Ut * np.tan(phi)  # implied total axial velocity consistent with phi
    alpha = theta - phi
    Cl, Cd = airfoil_mod.get_cl_cd(alpha, airfoil_config)
    U = np.sqrt(Ut ** 2 + Up ** 2)
    dT_BE = B * 0.5 * rho * U ** 2 * chord * (Cl * np.cos(phi) - Cd * np.sin(phi)) * dr
    return dT_BE, Up, alpha, Cl, Cd, U


def _momentum_thrust(phi, Ut, V_axial, r, dr, r_hat, rho, B):
    """
    Given a trial inflow angle phi, compute the annular momentum-theory
    differential thrust dT_mom = 4 pi r rho F Up vi dr, using the
    Prandtl tip-loss factor F evaluated at this same trial phi
    (self-consistent coupling). vi = Up - V_axial is the induced
    velocity implied by this phi.
    """
    Up = Ut * np.tan(phi)
    vi = Up - V_axial
    F = losses_mod.prandtl_tip_loss(r_hat, phi, B)
    dT_mom = 4.0 * np.pi * r * rho * F * Up * vi * dr
    return dT_mom, F, vi


def solve_station_inflow(r, dr, r_hat, chord, theta, Omega, V_axial, rho, B,
                          airfoil_config):
    """
    Solve for the converged inflow angle phi at a single radial station
    by balancing blade-element and momentum-theory thrust.

    Parameters
    ----------
    V_axial : float
        Freestream axial velocity through the disk, m/s.
        0.0 = hover, >0 = climb or axial forward flight, <0 = descent
        (see the module-level NOTE ON DESCENT above -- not validated
        for the vortex-ring-state regime).

    Returns
    -------
    StationResult
    """
    Ut = Omega * r

    def residual(phi):
        dT_BE, _, _, _, _, _ = _blade_element_thrust(
            phi, Ut, V_axial, r, dr, chord, theta, rho, B, airfoil_config)
        dT_mom, _, _ = _momentum_thrust(phi, Ut, V_axial, r, dr, r_hat, rho, B)
        return dT_BE - dT_mom

    converged = False
    solver_used = None
    iterations = 0
    phi_solution = None

    # --- Attempt 1: bracketed root-find (robust, no derivative needed) ---
    phi_scan = np.linspace(PHI_LOWER_BOUND, PHI_UPPER_BOUND, BRACKET_SEARCH_POINTS)
    residual_scan = np.array([residual(p) for p in phi_scan])
    sign_changes = np.where(np.diff(np.sign(residual_scan)) != 0)[0]

    if len(sign_changes) > 0:
        i = sign_changes[0]
        try:
            phi_solution = brentq(residual, phi_scan[i], phi_scan[i + 1],
                                   xtol=1e-10, maxiter=100)
            converged = True
            solver_used = "brentq"
            iterations = -1  # brentq does not expose iteration count simply
        except (ValueError, RuntimeError):
            converged = False

    # --- Attempt 2: fallback -- relaxed fixed-point iteration on vi ---
    if not converged:
        vi = 0.05 * Omega * r  # crude initial guess: a few % of tip speed
        for it in range(1, FIXED_POINT_MAX_ITER + 1):
            phi_trial = np.arctan2(V_axial + vi, Ut)
            dT_BE, Up, alpha, Cl, Cd, U = _blade_element_thrust(
                phi_trial, Ut, V_axial, r, dr, chord, theta, rho, B, airfoil_config)
            F = losses_mod.prandtl_tip_loss(r_hat, phi_trial, B)
            Up_trial = V_axial + vi
            # Solve dT_BE = 4 pi r rho F * Up * vi_new dr for vi_new
            # directly (Up held fixed from the current trial -- standard
            # Gauss-Seidel-style update, consistent with the relaxation
            # already applied below).
            denom = 4.0 * np.pi * r * rho * F * Up_trial * dr
            if abs(denom) < 1e-12 or dT_BE <= 0.0:
                vi_new = 0.0
            else:
                vi_new = dT_BE / denom
            vi_updated = vi + FIXED_POINT_RELAXATION * (vi_new - vi)
            if abs(vi_updated - vi) < FIXED_POINT_TOL:
                vi = vi_updated
                converged = True
                iterations = it
                solver_used = "fixed_point_fallback"
                break
            vi = vi_updated
        phi_solution = np.arctan2(V_axial + vi, Ut)
        if not converged:
            iterations = FIXED_POINT_MAX_ITER
            solver_used = "fixed_point_fallback_NOT_CONVERGED"

    # --- Final evaluation at the (converged or best-effort) phi ---
    dT_BE, Up, alpha, Cl, Cd, U = _blade_element_thrust(
        phi_solution, Ut, V_axial, r, dr, chord, theta, rho, B, airfoil_config)
    dT_mom, F, vi = _momentum_thrust(phi_solution, Ut, V_axial, r, dr, r_hat, rho, B)
    dQ = B * 0.5 * rho * U ** 2 * chord * (Cl * np.sin(phi_solution)
                                            + Cd * np.cos(phi_solution)) * r * dr

    return StationResult(
        r=r, dr=dr, r_hat=r_hat, chord=chord, theta=theta, phi=phi_solution,
        alpha=alpha, Cl=Cl, Cd=Cd, F=F, U=U, vi=vi,
        dT=dT_BE, dQ=dQ, converged=converged, solver_used=solver_used,
        iterations=iterations,
    )


class RotorAxialResult:
    """
    Aggregated rotor-level result for any axisymmetric axial-flow case
    (hover, climb/descent, or axial forward flight): integrated
    thrust/torque/power, nondimensional coefficients, propulsive
    efficiency (meaningful only for V_axial > 0), and the full list of
    per-station results (consumed by limits.py for stall/Mach checks).
    """

    def __init__(self, T, Q, P, CT, CQ, CP, FM, eta_propulsive, V_axial,
                 stations, all_converged, R, Omega, atmosphere):
        self.T = T
        self.Q = Q
        self.P = P
        self.CT = CT
        self.CQ = CQ
        self.CP = CP
        self.FM = FM
        self.eta_propulsive = eta_propulsive
        self.V_axial = V_axial
        self.stations = stations
        self.all_converged = all_converged
        self.R = R
        self.Omega = Omega
        self.atmosphere = atmosphere

    def __repr__(self):
        conv = "OK" if self.all_converged else "*** NOT ALL CONVERGED ***"
        eta_str = (f"{self.eta_propulsive:.4f}"
                   if not np.isnan(self.eta_propulsive) else "n/a (hover)")
        return (f"RotorAxialResult(V_axial={self.V_axial:.2f} m/s, "
                f"T={self.T:.3f} N, Q={self.Q:.4f} N.m, P={self.P:.2f} W, "
                f"CT={self.CT:.6f}, CP={self.CP:.6f}, FM={self.FM:.4f}, "
                f"eta_prop={eta_str}, convergence={conv})")


# Backward-compatible alias: Phase 1 code/tests refer to RotorHoverResult.
RotorHoverResult = RotorAxialResult


def solve_rotor_axial_flow(geometry, atmosphere_state, Omega, collective_rad,
                            airfoil_config, V_axial=0.0, n_stations=30):
    """
    Solve the full rotor for any axisymmetric axial-flow condition:
    hover (V_axial=0), climb/descent, or axial forward flight
    (propeller mode). Iterates the inflow at every radial station, then
    integrates to get thrust, torque, power, and the standard
    nondimensional rotor coefficients.

    Parameters
    ----------
    geometry : src.geometry.RotorGeometry
    atmosphere_state : src.atmosphere.AtmosphereState
    Omega : float
        Rotor rotational speed, RAD/S. (Convert from RPM: Omega = RPM*2*pi/60.)
    collective_rad : float
        Collective pitch angle, RADIANS, applied uniformly plus the
        geometric twist(r) from geometry.twist(r).
    airfoil_config : dict
        Passed straight through to airfoil.get_cl_cd().
    V_axial : float, optional
        Freestream axial velocity through the disk, m/s. Default 0.0
        (hover). Positive = climb or axial forward flight (propeller
        mode, rotor axis aligned with freestream). Negative = descent
        (NOT validated for vortex-ring-state -- see module docstring).
    n_stations : int
        Number of radial stations for the integration.

    Returns
    -------
    RotorAxialResult
    """
    if Omega <= 0.0:
        raise ValueError(f"Omega must be positive, got {Omega} rad/s")

    r, dr, r_hat = geometry.radial_stations(n_stations)
    rho = atmosphere_state.rho
    B = geometry.B

    stations = []
    T_total = 0.0
    Q_total = 0.0
    all_converged = True

    for i in range(n_stations):
        chord_i = float(geometry.chord(r[i]))
        theta_i = float(collective_rad + geometry.twist(r[i]))
        st = solve_station_inflow(
            r=r[i], dr=dr[i], r_hat=r_hat[i], chord=chord_i, theta=theta_i,
            Omega=Omega, V_axial=V_axial, rho=rho, B=B,
            airfoil_config=airfoil_config,
        )
        stations.append(st)
        T_total += st.dT
        Q_total += st.dQ
        if not st.converged:
            all_converged = False

    P_total = Q_total * Omega

    A = np.pi * geometry.R ** 2
    Vtip = Omega * geometry.R
    CT = T_total / (rho * A * Vtip ** 2)
    CQ = Q_total / (rho * A * Vtip ** 2 * geometry.R)
    CP = P_total / (rho * A * Vtip ** 3)

    # Figure of Merit (hover efficiency metric): only meaningful for
    # V_axial = 0. Still computed generically here (it reduces to the
    # correct hover value when V_axial=0); interpret with care outside
    # hover -- callers doing forward-flight studies should look at
    # eta_propulsive instead, not FM.
    #   FM = CT^(3/2) / (sqrt(2) * CP)
    if CP > 0.0 and CT > 0.0:
        FM = CT ** 1.5 / (np.sqrt(2.0) * CP)
    else:
        FM = float("nan")

    # Propulsive efficiency: useful (thrust) power out over shaft power
    # in. Only physically meaningful when there is a freestream to do
    # useful work against (V_axial > 0, i.e. climb or forward flight).
    # In hover (V_axial=0) this is identically zero by definition (no
    # translational useful work), so we report NaN there instead of a
    # misleading 0.0, to make clear "not applicable" rather than "zero
    # efficiency".
    if V_axial > 0.0 and P_total > 0.0:
        eta_propulsive = T_total * V_axial / P_total
    else:
        eta_propulsive = float("nan")

    return RotorAxialResult(
        T=T_total, Q=Q_total, P=P_total, CT=CT, CQ=CQ, CP=CP, FM=FM,
        eta_propulsive=eta_propulsive, V_axial=V_axial,
        stations=stations, all_converged=all_converged,
        R=geometry.R, Omega=Omega, atmosphere=atmosphere_state,
    )


def solve_rotor_hover(geometry, atmosphere_state, Omega, collective_rad,
                       airfoil_config, n_stations=30):
    """
    Phase-1-compatible thin wrapper: hover is simply the V_axial=0
    special case of solve_rotor_axial_flow(). Kept as a separate,
    clearly named entry point because "hover" is the primary Milestone 1
    operating condition and most callers (validation, hover maps) only
    ever need this case.
    """
    return solve_rotor_axial_flow(
        geometry=geometry, atmosphere_state=atmosphere_state, Omega=Omega,
        collective_rad=collective_rad, airfoil_config=airfoil_config,
        V_axial=0.0, n_stations=n_stations,
    )


if __name__ == "__main__":
    # Minimal end-to-end smoke test using the Knight & Hefner geometry
    # with PLACEHOLDER RPM/collective (see config/validation_rotor.yaml
    # for the DATA REQUIRED flags -- these numbers are NOT validated
    # experimental operating points, just enough to exercise the solver).
    from src.geometry import RotorGeometry
    from src.atmosphere import isa_atmosphere

    geom = RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508,
                          twist_root_deg=0.0, twist_tip_deg=0.0)
    atm = isa_atmosphere(altitude_m=0.0, delta_isa_K=0.0)
    RPM_placeholder = 1200.0  # *** PLACEHOLDER, see DATA REQUIRED note ***
    Omega = RPM_placeholder * 2 * np.pi / 60.0
    collective_deg_placeholder = 8.0  # *** PLACEHOLDER ***

    airfoil_cfg = {"model": "knight_hefner"}

    # Hover check
    result_hover = solve_rotor_hover(
        geometry=geom, atmosphere_state=atm, Omega=Omega,
        collective_rad=np.deg2rad(collective_deg_placeholder),
        airfoil_config=airfoil_cfg, n_stations=30,
    )
    print("Hover:", result_hover)
    assert result_hover.T > 0.0, "Thrust should be positive at positive collective in hover"
    assert result_hover.P > 0.0, "Power should be positive in hover"
    assert result_hover.all_converged, "All stations should converge for this benign case"
    assert np.isnan(result_hover.eta_propulsive), "eta_propulsive should be n/a in hover"

    # Axial forward-flight check (propeller mode) at an arbitrary
    # PLACEHOLDER forward speed and a HIGHER collective than the hover
    # case above (needed so alpha stays positive once phi rises with
    # the added axial velocity -- otherwise thrust goes negative, which
    # is correct physics, not a bug, but not useful for this smoke test).
    collective_fwd_placeholder_deg = 12.0  # *** PLACEHOLDER ***
    V_fwd_placeholder = 10.0  # m/s, PLACEHOLDER
    result_fwd = solve_rotor_axial_flow(
        geometry=geom, atmosphere_state=atm, Omega=Omega,
        collective_rad=np.deg2rad(collective_fwd_placeholder_deg),
        airfoil_config=airfoil_cfg, V_axial=V_fwd_placeholder, n_stations=30,
    )
    print("Axial forward flight:", result_fwd)
    assert result_fwd.all_converged
    assert 0.0 < result_fwd.eta_propulsive < 1.0, \
        "Propulsive efficiency should be a fraction between 0 and 1 here"
