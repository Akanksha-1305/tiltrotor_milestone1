"""
geometry.py

Blade geometry definition and radial discretization for the BEMT solver.

A rotor blade is described by:
    R            - blade radius (tip), m
    root_cutout  - radial start of the aerodynamically active blade, m
    B            - number of blades
    chord(r)     - chord distribution, m, as a function of radius
    twist(r)     - built-in twist distribution, rad, as a function of radius
                   (this is geometric twist only; collective pitch is
                   added separately in bemt.py)

Chord and twist are implemented as simple LINEAR distributions because
that is what the design-variable studies (taper ratio, linear twist)
in the brief require. This is easy to extend to arbitrary distributions
later (e.g. by swapping in an interpolated array) without touching the
BEMT solver, since the solver only ever calls geometry.chord(r) and
geometry.twist(r).
"""

import numpy as np


class RotorGeometry:
    """
    Rotor blade geometry with linear chord taper and linear twist.

    Parameters
    ----------
    R : float
        Blade radius (tip), m.
    root_cutout : float
        Radius at which the aerodynamically active blade begins, m.
        (Region inboard of this is assumed to produce no useful lift,
        consistent with "root loss may be omitted" in the brief -- we
        simply do not integrate loads inboard of root_cutout at all.)
    B : int
        Number of blades.
    root_chord : float
        Chord at the root_cutout station, m.
    tip_chord : float
        Chord at the blade tip, m. Set equal to root_chord for a
        rectangular (untapered) blade.
    twist_root_deg : float
        Built-in geometric twist at the root_cutout station, deg.
        (Positive = leading edge up / nose-up, same convention as the
        collective pitch added later.)
    twist_tip_deg : float
        Built-in geometric twist at the tip, deg. For an untwisted
        blade, set equal to twist_root_deg (i.e. 0 total twist).
    """

    def __init__(self, R, root_cutout, B, root_chord, tip_chord,
                 twist_root_deg=0.0, twist_tip_deg=0.0):
        if R <= root_cutout:
            raise ValueError("R must be greater than root_cutout")
        if B < 1:
            raise ValueError("Number of blades B must be >= 1")
        if root_chord <= 0 or tip_chord <= 0:
            raise ValueError("Chord values must be positive")

        self.R = R
        self.root_cutout = root_cutout
        self.B = B
        self.root_chord = root_chord
        self.tip_chord = tip_chord
        self.twist_root_rad = np.deg2rad(twist_root_deg)
        self.twist_tip_rad = np.deg2rad(twist_tip_deg)

    @property
    def taper_ratio(self):
        """Tip chord / root chord. 1.0 = rectangular (untapered) blade."""
        return self.tip_chord / self.root_chord

    @property
    def total_twist_deg(self):
        """Linear twist from root_cutout to tip, deg (root minus tip)."""
        return np.rad2deg(self.twist_root_rad - self.twist_tip_rad)

    @property
    def solidity(self):
        """
        Rotor solidity sigma = B * c_avg / (pi * R), using the mean
        chord (average of root and tip chord for a linear taper).
        This is the standard "thrust-weighted-ish" definition used for
        reporting a single solidity number; the BEMT solver itself uses
        the LOCAL chord at each station, not this average.
        """
        c_avg = 0.5 * (self.root_chord + self.tip_chord)
        return self.B * c_avg / (np.pi * self.R)

    def chord(self, r):
        """
        Local chord at radius r [m], linear interpolation between
        root_chord (at root_cutout) and tip_chord (at R).
        """
        r = np.asarray(r, dtype=float)
        span = self.R - self.root_cutout
        frac = (r - self.root_cutout) / span
        return self.root_chord + frac * (self.tip_chord - self.root_chord)

    def twist(self, r):
        """
        Local built-in geometric twist at radius r [m], in RADIANS.
        Linear interpolation between twist_root_rad (at root_cutout)
        and twist_tip_rad (at R). This is added to collective pitch
        in bemt.py to get the total local blade pitch angle theta(r).
        """
        r = np.asarray(r, dtype=float)
        span = self.R - self.root_cutout
        frac = (r - self.root_cutout) / span
        return self.twist_root_rad + frac * (self.twist_tip_rad - self.twist_root_rad)

    def radial_stations(self, n_stations=30):
        """
        Build a radial discretization of the active blade span,
        from root_cutout to R (inclusive of both endpoints).

        Returns
        -------
        r : ndarray, shape (n_stations,)
            Radial position of each station, m.
        dr : ndarray, shape (n_stations,)
            Width of the annulus represented by each station, m.
            Computed so that dr sums exactly to (R - root_cutout),
            using the midpoint-of-panel convention: each station is the
            centre of a small radial panel, and dr is that panel's width.
        r_hat : ndarray, shape (n_stations,)
            Nondimensional radius r / R.
        """
        if n_stations < 3:
            raise ValueError("n_stations should be at least 3 for a "
                              "meaningful radial integration")

        # Panel edges span the active blade uniformly; station r sits at
        # the centre of each panel (standard blade-element practice --
        # avoids evaluating exactly at the singular tip, r_hat = 1).
        edges = np.linspace(self.root_cutout, self.R, n_stations + 1)
        r = 0.5 * (edges[:-1] + edges[1:])
        dr = np.diff(edges)
        r_hat = r / self.R
        return r, dr, r_hat


if __name__ == "__main__":
    # Quick manual sanity check.
    geom = RotorGeometry(R=0.762, root_cutout=0.125, B=2,
                          root_chord=0.0508, tip_chord=0.0508,
                          twist_root_deg=0.0, twist_tip_deg=0.0)
    r, dr, r_hat = geom.radial_stations(10)
    print("r        :", np.round(r, 4))
    print("dr       :", np.round(dr, 4))
    print("r_hat    :", np.round(r_hat, 4))
    print("chord(r) :", np.round(geom.chord(r), 4))
    print("twist(r) :", np.round(np.rad2deg(geom.twist(r)), 4), "deg")
    print("sum(dr)  :", dr.sum(), " (should equal R - root_cutout =",
          geom.R - geom.root_cutout, ")")
    assert abs(dr.sum() - (geom.R - geom.root_cutout)) < 1e-9
    assert abs(geom.taper_ratio - 1.0) < 1e-9
