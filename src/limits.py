"""
limits.py

Aerodynamic and mechanical LIMIT CHECKS on a completed BEMT rotor
solution (src.bemt.RotorAxialResult). This module does not solve
anything -- it only inspects an already-converged (or not) result and
reports where the rotor is operating outside adopted limits.

Three independent checks are provided, matching the brief's explicit
requirements (rotor-performance estimator must report "stall and
tip-Mach checks" and "convergence"):

    1. Stall check       -- compares each station's alpha against a
                              CONFIGURED alpha_stall_deg threshold.
    2. Tip Mach check     -- compares the local Mach number at each
                              station (and specifically at the tip)
                              against a CONFIGURED Mach limit.
    3. Convergence check  -- flags any station whose inflow iteration
                              did not converge.

IMPORTANT -- stall criterion honesty (see also src/airfoil.py docstring):
The Knight & Hefner Cl/Cd model given in the brief is a linear,
non-stalling analytic model -- it has NO physical stall built in, Cl
just keeps climbing with alpha forever. "Stall" as reported by this
module is therefore NOT a validated aerodynamic stall onset; it is
purely "alpha exceeded the configured threshold", i.e. a PROJECT
ASSUMPTION used to flag high-angle-of-attack operating points for
engineering judgement. This module never claims otherwise in its
output.
"""

import numpy as np


class StallReport:
    """Result of a stall check against a configured alpha_stall threshold."""

    def __init__(self, alpha_stall_rad, stalled_mask, n_stations,
                 max_alpha_rad, max_alpha_r_hat):
        self.alpha_stall_rad = alpha_stall_rad
        self.stalled_mask = stalled_mask          # bool array, one per station
        self.n_stations = n_stations
        self.n_stalled = int(np.sum(stalled_mask))
        self.fraction_stalled = self.n_stalled / n_stations if n_stations else 0.0
        self.max_alpha_rad = max_alpha_rad
        self.max_alpha_r_hat = max_alpha_r_hat    # r_hat at which max alpha occurs
        self.any_stalled = self.n_stalled > 0

    def __repr__(self):
        return (f"StallReport(threshold={np.rad2deg(self.alpha_stall_rad):.1f} deg "
                f"[PROJECT ASSUMPTION], stalled={self.n_stalled}/{self.n_stations} "
                f"({self.fraction_stalled:.1%}), "
                f"max_alpha={np.rad2deg(self.max_alpha_rad):.2f} deg "
                f"at r_hat={self.max_alpha_r_hat:.3f})")


def check_stall(result, alpha_stall_deg):
    """
    Compare every station's alpha against a configured stall-angle
    threshold (degrees, converted to radians internally).

    Parameters
    ----------
    result : src.bemt.RotorAxialResult
    alpha_stall_deg : float
        Configured [PROJECT ASSUMPTION] stall angle, degrees. Read this
        from a config file (e.g. validation_rotor.yaml
        stall_criterion.alpha_stall_deg) -- never hard-code it here.

    Returns
    -------
    StallReport
    """
    alpha_stall_rad = np.deg2rad(alpha_stall_deg)
    alphas = np.array([st.alpha for st in result.stations])
    r_hats = np.array([st.r_hat for st in result.stations])

    stalled_mask = alphas > alpha_stall_rad
    i_max = int(np.argmax(alphas))

    return StallReport(
        alpha_stall_rad=alpha_stall_rad,
        stalled_mask=stalled_mask,
        n_stations=len(result.stations),
        max_alpha_rad=float(alphas[i_max]),
        max_alpha_r_hat=float(r_hats[i_max]),
    )


class MachReport:
    """Result of a tip/local Mach number check against a configured limit."""

    def __init__(self, mach_limit, station_mach, tip_mach, max_mach,
                 max_mach_r_hat, exceeded_mask):
        self.mach_limit = mach_limit
        self.station_mach = station_mach   # array, local relative-velocity Mach per station
        self.tip_mach = tip_mach           # Omega*R / a  (rotational tip Mach, no axial component)
        self.max_mach = max_mach           # max local Mach anywhere on the blade
        self.max_mach_r_hat = max_mach_r_hat
        self.exceeded_mask = exceeded_mask  # bool array, one per station
        self.n_exceeded = int(np.sum(exceeded_mask))
        self.limit_exceeded = self.n_exceeded > 0

    def __repr__(self):
        flag = " *** LIMIT EXCEEDED ***" if self.limit_exceeded else ""
        return (f"MachReport(tip_Mach={self.tip_mach:.4f}, "
                f"max_local_Mach={self.max_mach:.4f} at "
                f"r_hat={self.max_mach_r_hat:.3f}, limit={self.mach_limit:.3f}"
                f"{flag})")


def check_tip_mach(result, mach_limit):
    """
    Compute the rotational tip Mach number and the local Mach number
    (based on the full resultant relative velocity U, including any
    axial component) at every station, and compare against a
    configured Mach limit.

    Parameters
    ----------
    result : src.bemt.RotorAxialResult
    mach_limit : float
        Configured maximum allowable Mach number (e.g. 0.85-0.92 for a
        conventional airfoil before drag-divergence). This is a
        [PROJECT ASSUMPTION] design limit -- read it from a config
        file, never hard-code it here.

    Returns
    -------
    MachReport
    """
    a = result.atmosphere.a  # local speed of sound at the solved altitude
    tip_mach = (result.Omega * result.R) / a

    station_mach = np.array([st.U / a for st in result.stations])
    r_hats = np.array([st.r_hat for st in result.stations])

    i_max = int(np.argmax(station_mach))
    exceeded_mask = station_mach > mach_limit

    return MachReport(
        mach_limit=mach_limit,
        station_mach=station_mach,
        tip_mach=float(tip_mach),
        max_mach=float(station_mach[i_max]),
        max_mach_r_hat=float(r_hats[i_max]),
        exceeded_mask=exceeded_mask,
    )


class ConvergenceReport:
    """Result of checking every station's inflow-solver convergence flag."""

    def __init__(self, n_stations, non_converged_r_hat, non_converged_solver):
        self.n_stations = n_stations
        self.non_converged_r_hat = non_converged_r_hat
        self.non_converged_solver = non_converged_solver
        self.n_non_converged = len(non_converged_r_hat)
        self.all_converged = self.n_non_converged == 0

    def __repr__(self):
        if self.all_converged:
            return f"ConvergenceReport(all {self.n_stations} stations converged)"
        return (f"ConvergenceReport(*** {self.n_non_converged}/{self.n_stations} "
                f"stations NOT converged *** at r_hat={self.non_converged_r_hat})")


def check_convergence(result):
    """
    Report which (if any) radial stations failed to converge their
    inflow solution. This simply surfaces the per-station converged
    flags already computed in bemt.py -- it does not re-solve anything.

    Parameters
    ----------
    result : src.bemt.RotorAxialResult

    Returns
    -------
    ConvergenceReport
    """
    non_converged_r_hat = [st.r_hat for st in result.stations if not st.converged]
    non_converged_solver = [st.solver_used for st in result.stations if not st.converged]
    return ConvergenceReport(
        n_stations=len(result.stations),
        non_converged_r_hat=non_converged_r_hat,
        non_converged_solver=non_converged_solver,
    )


class LimitsReport:
    """
    Aggregated feasibility report combining stall, tip-Mach, and
    convergence checks. `feasible` is True only if none of the three
    adopted limits are violated -- this is the single flag that
    Mission Planner v1 (Phase 7) will consult at every timestep to
    decide whether an operating point is usable.
    """

    def __init__(self, stall_report, mach_report, convergence_report):
        self.stall_report = stall_report
        self.mach_report = mach_report
        self.convergence_report = convergence_report
        self.feasible = (not stall_report.any_stalled
                          and not mach_report.limit_exceeded
                          and convergence_report.all_converged)

    def __repr__(self):
        status = "FEASIBLE" if self.feasible else "*** INFEASIBLE ***"
        return (f"LimitsReport({status})\n"
                f"    {self.stall_report}\n"
                f"    {self.mach_report}\n"
                f"    {self.convergence_report}")

    def first_violated_constraint(self):
        """
        Return a short string naming the first violated constraint, in
        the fixed priority order [convergence, stall, tip Mach], or
        None if the operating point is feasible. Used by the mission
        planner (Phase 7) to report "reason for mission failure" per
        the brief's Section 14 requirement.
        """
        if not self.convergence_report.all_converged:
            return "BEMT_NOT_CONVERGED"
        if self.stall_report.any_stalled:
            return "STALL_LIMIT_EXCEEDED"
        if self.mach_report.limit_exceeded:
            return "TIP_MACH_LIMIT_EXCEEDED"
        return None


def evaluate_limits(result, alpha_stall_deg, mach_limit):
    """
    Convenience wrapper: run all three checks and return the aggregated
    LimitsReport. This is the single function most callers (main.py,
    hover maps, mission planner) should use.

    Parameters
    ----------
    result : src.bemt.RotorAxialResult
    alpha_stall_deg : float
        [PROJECT ASSUMPTION] stall threshold, degrees.
    mach_limit : float
        [PROJECT ASSUMPTION] Mach number design limit.

    Returns
    -------
    LimitsReport
    """
    stall_report = check_stall(result, alpha_stall_deg)
    mach_report = check_tip_mach(result, mach_limit)
    convergence_report = check_convergence(result)
    return LimitsReport(stall_report, mach_report, convergence_report)


if __name__ == "__main__":
    # Quick manual sanity check using the validation rotor.
    from src.geometry import RotorGeometry
    from src.atmosphere import isa_atmosphere
    from src.bemt import solve_rotor_hover, solve_rotor_axial_flow

    geom = RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508)
    atm = isa_atmosphere(0.0, 0.0)
    Omega = 1200.0 * 2 * np.pi / 60.0
    airfoil_cfg = {"model": "knight_hefner"}

    # Benign case: should be feasible.
    benign = solve_rotor_hover(geom, atm, Omega, np.deg2rad(8.0), airfoil_cfg, 30)
    report_benign = evaluate_limits(benign, alpha_stall_deg=12.0, mach_limit=0.85)
    print("Benign case:\n", report_benign, sep="")
    assert report_benign.feasible
    assert report_benign.first_violated_constraint() is None

    # Deliberately push collective very high to force the configured
    # "stall" threshold to trip (this is a PROJECT-ASSUMPTION threshold,
    # not real aerodynamic stall -- see module docstring).
    high_alpha = solve_rotor_hover(geom, atm, Omega, np.deg2rad(20.0), airfoil_cfg, 30)
    report_high = evaluate_limits(high_alpha, alpha_stall_deg=12.0, mach_limit=0.85)
    print("\nHigh-collective case:\n", report_high, sep="")
    assert not report_high.feasible
    assert report_high.first_violated_constraint() == "STALL_LIMIT_EXCEEDED"

    # Deliberately push RPM very high to trip the Mach limit.
    Omega_fast = 8000.0 * 2 * np.pi / 60.0
    fast = solve_rotor_axial_flow(geom, atm, Omega_fast, np.deg2rad(4.0),
                                   airfoil_cfg, V_axial=0.0, n_stations=30)
    report_fast = evaluate_limits(fast, alpha_stall_deg=12.0, mach_limit=0.85)
    print("\nHigh-RPM case:\n", report_fast, sep="")
    assert report_fast.mach_report.limit_exceeded
    assert report_fast.first_violated_constraint() == "TIP_MACH_LIMIT_EXCEEDED"
