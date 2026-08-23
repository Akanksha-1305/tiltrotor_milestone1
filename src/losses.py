"""
losses.py

Prandtl tip-loss correction.

Physical meaning
-----------------
Simple (unloss-corrected) momentum theory assumes an infinite number of
blades, so the induced velocity is smooth and continuous all the way to
the tip. In reality, a finite number of blades B produces a helical
vortex wake, and near the tip the induced velocity is strongly
influenced by the tip vortex of the SAME blade (which is very close by)
rather than by an "averaged" annulus of vorticity. This causes the
loading to fall to zero exactly AT the tip (r_hat = 1), rather than
staying finite as simple momentum theory would predict.

Prandtl's tip-loss factor F(r_hat) is an approximate correction that
multiplies the induced velocity (or equivalently scales the effective
disk area) in the momentum-theory side of the BEMT balance, so that:
    - F -> 1 in the middle of the blade (loss is negligible there)
    - F -> 0 as r_hat -> 1 (loading forced to zero exactly at the tip)

How it enters the BEMT equations
----------------------------------
In this project, F multiplies the momentum-theory thrust differential:
    dT_momentum = 4 * pi * r * rho * F * vi^2 * dr      (hover, Vc = 0)
so that a SMALLER F (near the tip) reduces the momentum-theory thrust
capacity at that radius, which — when balanced against the unchanged
blade-element thrust — forces the solver toward a higher local induced
velocity vi near the tip and a correspondingly lower net lift there.
This is the standard way F is used in BEMT (see e.g. Leishman,
"Principles of Helicopter Aerodynamics").

Numerical handling of singularities
--------------------------------------
The classic closed form is:
    f = (B/2) * (1 - r_hat) / (r_hat * sin(phi))
    F = (2/pi) * arccos( exp(-f) )

Two singular/edge cases are guarded here:
    1. sin(phi) -> 0 (phi -> 0, e.g. at very low disk loading or at the
       very start of the iteration when a bad initial guess is used)
       would make f -> infinity, which is mathematically fine
       (F -> 0), but exp(-f) can underflow to exactly 0.0 in floating
       point, and arccos(0.0)... = pi/2 is still fine numerically, we
       only guard sin(phi) itself against being exactly zero to avoid
       a ZeroDivisionError.
    2. r_hat -> 1 (tip) makes the numerator (1 - r_hat) -> 0, so f -> 0
       and F -> (2/pi)*arccos(1) = 0 exactly, which is the CORRECT
       physical limit (zero loading at the tip), so no special
       handling is needed there beyond avoiding r_hat = 0 in the
       denominator (which cannot occur since the root cutout is > 0
       by construction in geometry.py).

F is always clipped to the physical range [F_MIN, 1.0] to avoid feeding
exactly zero into the momentum-theory equation (which would make it
impossible to balance against any nonzero blade-element thrust and
would stall the root-finder).
"""

import numpy as np

F_MIN = 1e-4  # numerical floor so F is never exactly zero
SIN_PHI_MIN = 1e-6  # numerical floor to avoid divide-by-zero at phi = 0


def prandtl_tip_loss(r_hat, phi, B):
    """
    Compute the Prandtl tip-loss factor F at a single radial station.

    Parameters
    ----------
    r_hat : float
        Nondimensional radius, r / R, in (0, 1].
    phi : float
        Local inflow angle, RADIANS. Must be the CURRENT trial value
        used inside the BEMT root-find (see bemt.py) -- F is coupled to
        phi, so it is recomputed at every root-find evaluation, not
        precomputed once per station.
    B : int
        Number of blades.

    Returns
    -------
    F : float
        Tip-loss factor, clipped to [F_MIN, 1.0].
    """
    if not (0.0 < r_hat <= 1.0):
        raise ValueError(f"r_hat must be in (0, 1], got {r_hat}")

    sin_phi = np.sin(phi)
    if abs(sin_phi) < SIN_PHI_MIN:
        sin_phi = SIN_PHI_MIN if sin_phi >= 0 else -SIN_PHI_MIN

    f = (B / 2.0) * (1.0 - r_hat) / (r_hat * sin_phi)
    f = max(f, 0.0)  # f should be >= 0 for the physical (0<r_hat<=1,
    # 0<phi<pi/2) range; guard against transient negative
    # values during root-finding with an out-of-range trial phi.

    F = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-f), -1.0, 1.0))
    return float(np.clip(F, F_MIN, 1.0))


if __name__ == "__main__":
    # Quick manual sanity check: F should decrease toward the tip.
    B = 2
    phi = np.deg2rad(5.0)
    for r_hat in [0.2, 0.5, 0.8, 0.95, 0.99, 1.0]:
        F = prandtl_tip_loss(r_hat, phi, B)
        print(f"r_hat={r_hat:.2f}  F={F:.4f}")
    assert prandtl_tip_loss(0.99, phi, B) < prandtl_tip_loss(0.5, phi, B), \
        "F should be smaller near the tip than mid-span"
    assert abs(prandtl_tip_loss(1.0, phi, B) - 0.0) < 1e-3, \
        "F should approach 0 exactly at the tip"
