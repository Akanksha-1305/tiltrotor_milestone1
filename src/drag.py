"""
drag.py

Phase 8: fuselage parasite-drag model for airplane-mode (axial) cruise,
replacing the flat L/D=8 assumption used in Phase 7's mission planner.

This project has NO fuselage drag polar for the notional aircraft --
that is genuinely DATA REQUIRED for a real design (this aircraft does
not exist, so there is no wind-tunnel or CFD drag data to look up).
Rather than invent a full drag build-up, this module uses the classic
"equivalent flat-plate area" f (m^2) approach:

    D_parasite = 0.5 * rho * V^2 * f

with f grounded in a REAL, cited helicopter's reported flat-plate area:
the UH-60L Black Hawk, f = 35.04 ft^2 = 3.255 m^2, from a NASA/Army
rotorcraft drag report (Flemming/Sikorsky UH-60 aerodynamics study --
see FLAT_PLATE_AREA_SOURCE_URL below).

IMPORTANT CAVEAT: this value is used DIRECTLY (not scaled to this
aircraft's size/weight), because no citable scaling law specific to
this aircraft class was available within this project's scope. The
UH-60 is a ~9-10 tonne single-main-rotor helicopter, roughly twice this
project's ~4.5 tonne twin-proprotor tiltrotor's gross weight, and a
tiltrotor fuselage/nacelle/wing combination has different specific
parasite drag characteristics than a helicopter fuselage. This is
therefore an ORDER-OF-MAGNITUDE anchor, not a validated value for this
aircraft -- flagged explicitly rather than presented as precise.

This also means the induced drag of a wing carrying weight in cruise is
NOT modeled (this project has no wing geometry/lift model) -- only
parasite drag is estimated, and total required thrust is set equal to
it (i.e. assumes the wing/aircraft combination is otherwise trimmed and
the rotors only need to overcome parasite drag, not also generate net
lift in cruise). A real analysis would need a wing lift/drag polar.
"""

import numpy as np

# [CITED] UH-60L Black Hawk equivalent flat-plate area.
FLAT_PLATE_AREA_M2 = 3.255  # 35.04 ft^2
FLAT_PLATE_AREA_SOURCE_URL = (
    "NASA/Army UH-60 rotorcraft aerodynamics drag study "
    "(equivalent flat-plate area comparison, UH-60A=35.14 ft^2 / "
    "UH-60L=35.04 ft^2)"
)


def parasite_drag_N(V_m_s, rho_kg_m3, flat_plate_area_m2=FLAT_PLATE_AREA_M2):
    """
    Equivalent flat-plate parasite drag: D = 0.5 * rho * V^2 * f.

    Parameters
    ----------
    V_m_s : float
        True airspeed, m/s. Must be >= 0.
    rho_kg_m3 : float
        Local air density, kg/m^3.
    flat_plate_area_m2 : float, optional
        Equivalent flat-plate area, m^2. Default is the module's
        [CITED] UH-60L value -- see module docstring caveat.

    Returns
    -------
    float : parasite drag, N
    """
    if V_m_s < 0:
        raise ValueError(f"V_m_s must be >= 0, got {V_m_s}")
    if rho_kg_m3 <= 0:
        raise ValueError(f"rho_kg_m3 must be positive, got {rho_kg_m3}")
    if flat_plate_area_m2 <= 0:
        raise ValueError(f"flat_plate_area_m2 must be positive, got {flat_plate_area_m2}")
    return 0.5 * rho_kg_m3 * V_m_s ** 2 * flat_plate_area_m2


if __name__ == "__main__":
    # Quick manual sanity check.
    from src.atmosphere import isa_atmosphere

    atm = isa_atmosphere(0.0, 0.0)
    for V in [20.0, 52.0, 78.0, 104.0]:
        D = parasite_drag_N(V, atm.rho)
        print(f"V={V:6.1f} m/s  D_parasite={D:8.1f} N")

    assert parasite_drag_N(0.0, atm.rho) == 0.0, "Zero airspeed should give zero drag"
    D_low = parasite_drag_N(50.0, atm.rho)
    D_high = parasite_drag_N(100.0, atm.rho)
    assert abs(D_high / D_low - 4.0) < 1e-9, "Drag should scale with V^2"
    print("\nAll drag.py sanity checks passed.")
