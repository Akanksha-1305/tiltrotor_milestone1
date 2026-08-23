"""
airfoil.py

Airfoil aerodynamic-coefficient interface.

This module is intentionally a thin DISPATCH layer: bemt.py never
hard-codes an airfoil model, it always calls get_cl_cd(alpha_rad, config)
and lets this module decide which underlying model to use. That is what
lets us later swap in a real (alpha, Cl, Cd) lookup table for the
tiltrotor design airfoil without touching the solver.

Angle convention
-----------------
ALL angles inside this module, and everywhere in the BEMT solver, are in
RADIANS. Configuration files may specify angles in degrees for human
readability (e.g. alpha_stall_deg), but those are converted to radians
immediately when read, and nothing downstream ever sees degrees.

Validation-rotor model (Knight & Hefner, 1937), given directly in the
project brief:
    Cl = 5.75 * alpha            (alpha in radians)
    Cd = 0.0113 + 1.25 * alpha^2 (alpha in radians)

This is a linear, unstalled thin-airfoil-theory model with NO built-in
stall behaviour -- Cl keeps climbing linearly forever. Stall is therefore
handled OUTSIDE this function, in limits.py (Phase 2), by comparing the
computed alpha against a configured stall-angle threshold. This module
does not decide what "stalled" means.
"""

import numpy as np


def knight_hefner_cl_cd(alpha_rad):
    """
    Analytic linear Cl/Cd model for the Knight & Hefner (1937)
    validation rotor, exactly as given in the project brief table.

    Parameters
    ----------
    alpha_rad : float or ndarray
        Section angle of attack, RADIANS.

    Returns
    -------
    Cl, Cd : same shape as alpha_rad
    """
    alpha_rad = np.asarray(alpha_rad, dtype=float)
    Cl = 5.75 * alpha_rad
    Cd = 0.0113 + 1.25 * alpha_rad ** 2
    return Cl, Cd


def table_lookup_cl_cd(alpha_rad, table):
    """
    PLACEHOLDER for a real (alpha, Cl, Cd) airfoil table lookup, to be
    used for the designed tiltrotor airfoil in later phases.

    TODO (Phase 5): implement using np.interp against a loaded table
    with columns [alpha_deg, Cl, Cd], e.g. an XFOIL or wind-tunnel
    polar for the chosen airfoil. NOT IMPLEMENTED YET -- DATA REQUIRED:
    an actual airfoil polar file must be supplied (see
    data/airfoil/README.md, to be added in Phase 5).
    """
    raise NotImplementedError(
        "table_lookup_cl_cd is a Phase 5 placeholder. Supply an airfoil "
        "polar (alpha_deg, Cl, Cd) table before selecting "
        "model: 'table' in a config file."
    )


def get_cl_cd(alpha_rad, airfoil_config):
    """
    Dispatch to the correct airfoil model based on airfoil_config['model'].

    Parameters
    ----------
    alpha_rad : float or ndarray
        Section angle of attack, RADIANS.
    airfoil_config : dict
        Must contain key 'model'. Currently supported:
            'knight_hefner' -> knight_hefner_cl_cd()
            'table'         -> table_lookup_cl_cd() [NOT YET IMPLEMENTED]

    Returns
    -------
    Cl, Cd
    """
    model = airfoil_config.get("model", None)
    if model == "knight_hefner":
        return knight_hefner_cl_cd(alpha_rad)
    elif model == "table":
        return table_lookup_cl_cd(alpha_rad, airfoil_config.get("table"))
    else:
        raise ValueError(
            f"Unknown airfoil model '{model}'. Supported: "
            "'knight_hefner', 'table'."
        )


if __name__ == "__main__":
    # Quick manual sanity check.
    alpha_test_deg = np.array([-5.0, 0.0, 5.0, 10.0])
    alpha_test_rad = np.deg2rad(alpha_test_deg)
    Cl, Cd = knight_hefner_cl_cd(alpha_test_rad)
    for a_deg, cl, cd in zip(alpha_test_deg, Cl, Cd):
        print(f"alpha={a_deg:6.2f} deg  Cl={cl:7.4f}  Cd={cd:7.5f}")
    assert abs(Cl[1]) < 1e-9, "Cl should be 0 at alpha=0 for this model"
    assert Cd[1] == 0.0113, "Cd should equal Cd_min at alpha=0"
