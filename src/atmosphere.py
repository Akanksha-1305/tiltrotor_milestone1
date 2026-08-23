"""
atmosphere.py

International Standard Atmosphere (ISA) model, troposphere only
(0 - 11000 m). This is sufficient for the tiltrotor mission profiles
considered in Milestone 1 (hover near ground/mid altitude, cruise at
moderate altitude). If the aircraft design later requires altitudes
above 11 km, the stratosphere branch must be added -- currently NOT
implemented and will raise an error if requested.

Sign / unit convention:
    - Altitude h is geometric altitude above sea level, in metres.
    - delta_isa is a uniform temperature offset added on top of the
      standard-day temperature profile, in Kelvin (e.g. +20 for a hot day).
    - All outputs are SI (kg, m, s, K, Pa).
"""

import numpy as np

# ---- Sea-level standard-day constants (ISA) --------------------------
T0 = 288.15        # K, sea level standard temperature
P0 = 101325.0       # Pa, sea level standard pressure
RHO0 = 1.225        # kg/m^3, sea level standard density
LAPSE_RATE = 0.0065  # K/m, troposphere temperature lapse rate
G0 = 9.80665         # m/s^2, standard gravity
R_AIR = 287.05       # J/(kg.K), specific gas constant for dry air
GAMMA = 1.4          # ratio of specific heats for air

# Sutherland's law constants for dynamic viscosity of air
SUTHERLAND_MU0 = 1.716e-5   # Pa.s, reference viscosity at T_ref
SUTHERLAND_T0 = 273.15      # K, reference temperature
SUTHERLAND_S = 110.4        # K, Sutherland constant for air

TROPOPAUSE_ALT = 11000.0  # m, upper limit of this model


class AtmosphereState:
    """Simple container for the atmospheric properties at one altitude."""

    def __init__(self, altitude_m, delta_isa_K, temperature_K,
                 pressure_Pa, density_kg_m3, sound_speed_m_s,
                 viscosity_Pa_s):
        self.altitude_m = altitude_m
        self.delta_isa_K = delta_isa_K
        self.T = temperature_K
        self.p = pressure_Pa
        self.rho = density_kg_m3
        self.a = sound_speed_m_s
        self.mu = viscosity_Pa_s

    def __repr__(self):
        return (f"AtmosphereState(h={self.altitude_m:.1f} m, "
                f"dISA={self.delta_isa_K:+.1f} K, T={self.T:.2f} K, "
                f"rho={self.rho:.4f} kg/m3, a={self.a:.2f} m/s)")


def isa_atmosphere(altitude_m, delta_isa_K=0.0):
    """
    Compute ISA atmospheric properties at a given geometric altitude,
    with an optional uniform temperature offset (hot/cold day).

    Method:
        1. Standard-day temperature is computed from the ISA lapse rate.
        2. Pressure is computed from the STANDARD temperature profile
           (the offset does not change the pressure/altitude relation --
           this is the conventional "off-standard day" ISA treatment,
           consistent with how altimeters/engine decks are built).
        3. The actual (offset) temperature is then used with the ideal
           gas law to get the actual density at that pressure.

    Parameters
    ----------
    altitude_m : float
        Geometric altitude above sea level [m]. Must be 0 <= h <= 11000.
    delta_isa_K : float, optional
        Uniform temperature offset from the standard day [K]. Default 0.

    Returns
    -------
    AtmosphereState
    """
    if altitude_m < 0.0:
        raise ValueError(f"Altitude must be >= 0 m, got {altitude_m}")
    if altitude_m > TROPOPAUSE_ALT:
        raise NotImplementedError(
            f"Altitude {altitude_m} m exceeds the troposphere limit "
            f"({TROPOPAUSE_ALT} m) supported by this ISA model. "
            "Stratosphere branch is not implemented -- extend "
            "isa_atmosphere() if higher altitudes are needed."
        )

    # Standard-day temperature (no offset) -- used only for the
    # pressure/altitude relation, per the offset-day convention above.
    T_std = T0 - LAPSE_RATE * altitude_m

    # Pressure from the standard hydrostatic + ideal-gas troposphere relation
    exponent = G0 / (LAPSE_RATE * R_AIR)
    p = P0 * (T_std / T0) ** exponent

    # Actual temperature including the day-to-day offset
    T_actual = T_std + delta_isa_K
    if T_actual <= 0.0:
        raise ValueError(
            f"Non-physical negative absolute temperature ({T_actual:.2f} K) "
            f"resulted from delta_isa_K={delta_isa_K}. Check the offset."
        )

    # Density from ideal gas law using the ACTUAL temperature at the
    # STANDARD pressure computed above.
    rho = p / (R_AIR * T_actual)

    # Speed of sound uses the actual temperature.
    a = np.sqrt(GAMMA * R_AIR * T_actual)

    # Dynamic viscosity via Sutherland's law (also uses actual T).
    mu = (SUTHERLAND_MU0
          * (T_actual / SUTHERLAND_T0) ** 1.5
          * (SUTHERLAND_T0 + SUTHERLAND_S) / (T_actual + SUTHERLAND_S))

    return AtmosphereState(altitude_m, delta_isa_K, T_actual, p, rho, a, mu)


if __name__ == "__main__":
    # Quick manual sanity check when run directly.
    sl = isa_atmosphere(0.0, 0.0)
    print("Sea level standard day:", sl)
    assert abs(sl.rho - RHO0) < 1e-3, "Sea level density should match ISA rho0"

    hot_day = isa_atmosphere(0.0, 20.0)
    print("Sea level, ISA+20:", hot_day)
    assert hot_day.rho < sl.rho, "Hot day density must be lower than standard day"

    alt_5000 = isa_atmosphere(5000.0, 0.0)
    print("5000 m standard day:", alt_5000)
    assert alt_5000.rho < sl.rho, "Density must decrease with altitude"
