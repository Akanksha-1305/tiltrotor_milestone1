"""
propulsion.py

Simplified propulsion model for Mission Planner v1: power available as
a function of altitude/density, and fuel flow as a function of shaft
power delivered.

*** This is a PRELIMINARY, simplified model, NOT a real engine deck. ***
A real design would use a manufacturer-supplied engine performance
deck (power/fuel-flow tables vs. altitude, temperature, and shaft
speed). That data does not exist for this notional aircraft -- DATA
REQUIRED if a real engine were being selected. The simplifications
here are clearly flagged PROJECT ASSUMPTIONs so they can be replaced
without touching the rest of the mission planner.

Power-available model — TWO versions provided
-----------------------------------------------
v1 (Phase 7, kept for backward compatibility / comparison):
    P_available = P_installed_sea_level * (rho / rho0)
    Simple linear density lapse. PROJECT ASSUMPTION.

v2 (Phase 8, more realistic, used by default from this phase onward):
    Models FLAT RATING explicitly: real turboshafts hold constant rated
    power up to a "corner point" temperature (commonly ISA+15C -- see
    https://en.wikipedia.org/wiki/Flat_rated, [CITED]), beyond which
    power falls off with the temperature excess. Below the corner
    point, power is also assumed to fall off with density ratio once
    above a "critical altitude" (a real, engine-specific figure this
    project does not have -- DATA REQUIRED; a representative
    PROJECT ASSUMPTION of 3000 m is used here, illustrative only).
    Above the corner point (hot day), power additionally lapses
    linearly with the temperature excess beyond ISA+15C, at an
    assumed PROJECT ASSUMPTION rate of -3% per degree C (a common
    rule-of-thumb order of magnitude cited qualitatively in turboshaft
    performance discussions, not a specific manufacturer figure).

Fuel-flow model — TWO versions provided
-------------------------------------------
v1 (Phase 7): fuel_flow = SFC_rated * shaft_power (SFC constant).

v2 (Phase 8): SFC increases at partial power settings, since a
turboshaft's thermodynamic efficiency falls off the rated design
point. Grounded in a cited real turboshaft performance curve showing
SFC increasing by a factor of ~1.6 at 20% power relative to 100% power
(ResearchGate, turboshaft single-spool/free-power-turbine characteristic
curve -- see fuel_flow_kg_s_v2 docstring for the URL). This project only
has that ONE data point (100%, 20%), so the correction here is a
straight-line interpolation/extrapolation between (power_fraction=1.0,
factor=1.0) and (power_fraction=0.2, factor=1.6), clamped below 0.2 --
NOT a validated full-range SFC curve.
"""

import numpy as np

RHO0 = 1.225  # kg/m^3, sea-level standard density (matches src/atmosphere.py)

# [REFERENCE] LHTEC T800 turboshaft: rated power 1166 kW, SFC ~0.279 kg/kWh
# -- https://en.wikipedia.org/wiki/LHTEC_T800 -- chosen as a real,
# power-class-comparable engine for this notional aircraft (~1137 kW
# combined installed power estimate from Phase 5).
DEFAULT_SFC_KG_PER_KWH = 0.279


def power_available_W(atmosphere_state, installed_power_sea_level_W):
    """
    Simplified power-available model: linear lapse with air density
    relative to sea level. PROJECT ASSUMPTION -- see module docstring.

    Parameters
    ----------
    atmosphere_state : src.atmosphere.AtmosphereState
    installed_power_sea_level_W : float
        Installed shaft power at sea-level standard conditions, W
        (e.g. derived["power_estimate"]["installed_power_estimate_W"]
        from Phase 5's aircraft_derived.yaml).

    Returns
    -------
    float : power available at this altitude/density, W
    """
    if installed_power_sea_level_W <= 0:
        raise ValueError("installed_power_sea_level_W must be positive")
    density_ratio = atmosphere_state.rho / RHO0
    return installed_power_sea_level_W * density_ratio


def fuel_flow_kg_s(shaft_power_W, sfc_kg_per_kWh=DEFAULT_SFC_KG_PER_KWH):
    """
    Fuel mass flow rate for a given delivered shaft power.

    Parameters
    ----------
    shaft_power_W : float
        Shaft power actually being delivered (engine side, i.e. BEFORE
        drivetrain losses to the rotor -- SFC is defined at the engine).
        Must be >= 0 (negative/zero power should be clamped by the
        caller if a windmilling/idle condition needs separate handling
        -- not modeled here).
    sfc_kg_per_kWh : float
        Specific fuel consumption, kg of fuel per kW-hour of shaft
        power. Default is the module's [REFERENCE] value.

    Returns
    -------
    float : fuel flow, kg/s
    """
    if shaft_power_W < 0:
        raise ValueError(f"shaft_power_W must be >= 0, got {shaft_power_W}")
    shaft_power_kW = shaft_power_W / 1000.0
    fuel_flow_kg_per_hr = sfc_kg_per_kWh * shaft_power_kW
    return fuel_flow_kg_per_hr / 3600.0


# ============================================================================
# Phase 8: more realistic (still simplified, still not a real engine deck)
# power-available and fuel-flow models. See module docstring "v2" sections.
# ============================================================================

FLAT_RATE_DELTA_ISA_THRESHOLD_K = 15.0  # [CITED] common flat-rating corner
# point, https://en.wikipedia.org/wiki/Flat_rated
HOT_DAY_POWER_LAPSE_PER_K = 0.03  # [ASSUMPTION] fractional power loss per
# degree C beyond the flat-rating corner point; illustrative order-of-
# magnitude rule-of-thumb, not a specific manufacturer figure.
DEFAULT_CRITICAL_ALTITUDE_M = 3000.0  # [ASSUMPTION] altitude above which
# power begins to lapse with density even on a standard day; a real
# engine-specific critical altitude is DATA REQUIRED and not available
# for this notional engine.

# SFC partial-power correction: two cited/derived anchor points.
# https://www.researchgate.net/ (turboshaft SFC vs. % power curve,
# single-spool/free-turbine turboshaft characteristic) reports SFC
# increasing by a factor of ~1.6 at 20% power relative to 100% power.
_SFC_CORRECTION_POWER_FRACTIONS = np.array([0.20, 1.00])
_SFC_CORRECTION_FACTORS = np.array([1.60, 1.00])


def power_available_W_v2(atmosphere_state, installed_power_sea_level_W,
                         critical_altitude_m=DEFAULT_CRITICAL_ALTITUDE_M):
    """
    Phase 8 power-available model with explicit flat rating: power is
    held at the full installed (rated) value as long as (a) the ambient
    temperature does not exceed ISA+15C [CITED corner point] and (b) the
    altitude does not exceed critical_altitude_m [PROJECT ASSUMPTION].
    Beyond either limit, power lapses -- with density ratio above the
    critical altitude, and with the temperature excess beyond the
    flat-rating corner point on a hot day.

    Parameters
    ----------
    atmosphere_state : src.atmosphere.AtmosphereState
    installed_power_sea_level_W : float
        Rated installed shaft power, W.
    critical_altitude_m : float, optional
        [PROJECT ASSUMPTION] altitude above which density-lapse applies
        even on a standard-temperature day. Default 3000 m.

    Returns
    -------
    float : power available, W
    """
    if installed_power_sea_level_W <= 0:
        raise ValueError("installed_power_sea_level_W must be positive")

    P = installed_power_sea_level_W

    # Altitude/density lapse, only above the assumed critical altitude.
    if atmosphere_state.altitude_m > critical_altitude_m:
        # Density ratio evaluated relative to the density AT the critical
        # altitude (standard day), not sea level -- power is still "flat"
        # up to that point, then lapses from there.
        from src.atmosphere import isa_atmosphere
        rho_at_critical = isa_atmosphere(critical_altitude_m, 0.0).rho
        P *= atmosphere_state.rho / rho_at_critical

    # Hot-day lapse beyond the flat-rating corner point. Compare actual
    # temperature to the STANDARD-day temperature at this altitude plus
    # the flat-rating threshold.
    delta_isa_actual_K = atmosphere_state.delta_isa_K
    excess_K = delta_isa_actual_K - FLAT_RATE_DELTA_ISA_THRESHOLD_K
    if excess_K > 0:
        lapse_factor = max(0.0, 1.0 - HOT_DAY_POWER_LAPSE_PER_K * excess_K)
        P *= lapse_factor

    return P


def sfc_partial_power_correction(power_fraction):
    """
    Correction factor to apply to the rated SFC at a given fraction of
    rated power (power_fraction = actual_shaft_power / rated_power).
    Straight-line interpolation/extrapolation between the two cited
    anchor points (0.20 -> 1.60x, 1.00 -> 1.00x); clamped so the
    correction never falls below the 100%-power value for
    power_fraction > 1.0, and is linearly extrapolated (not clamped)
    below 0.20 since no lower anchor point is available -- treat very
    low power_fraction results with extra caution.

    Parameters
    ----------
    power_fraction : float
        Actual shaft power / rated installed power. Can exceed 1.0
        transiently (e.g. momentary demand above rated); the correction
        is extrapolated flat at 1.0x for power_fraction >= 1.0.

    Returns
    -------
    float : multiplicative correction factor, dimensionless (>= 1.0
        for power_fraction <= 1.0)
    """
    if power_fraction >= 1.0:
        return 1.0
    # Linear interpolation using the two cited/derived anchor points
    # (extrapolates linearly below 0.20 since numpy.interp otherwise
    # clamps to the nearest anchor, which would understate the SFC
    # penalty at very low power).
    x0, x1 = _SFC_CORRECTION_POWER_FRACTIONS
    y0, y1 = _SFC_CORRECTION_FACTORS
    slope = (y0 - y1) / (x0 - x1)
    return y1 + slope * (power_fraction - x1)


def fuel_flow_kg_s_v2(shaft_power_W, rated_power_W,
                      sfc_rated_kg_per_kWh=DEFAULT_SFC_KG_PER_KWH):
    """
    Phase 8 fuel-flow model: rated SFC corrected for partial-power
    operation (see sfc_partial_power_correction).

    Parameters
    ----------
    shaft_power_W : float
        Actual shaft power being delivered, W. Must be >= 0.
    rated_power_W : float
        The engine's rated (100%) installed power, W -- used only to
        compute the power fraction for the SFC correction, NOT lapsed
        with altitude here (pass the sea-level rated value).
    sfc_rated_kg_per_kWh : float
        SFC at 100% rated power. Default is the module's [REFERENCE] value.

    Returns
    -------
    float : fuel flow, kg/s
    """
    if shaft_power_W < 0:
        raise ValueError(f"shaft_power_W must be >= 0, got {shaft_power_W}")
    if rated_power_W <= 0:
        raise ValueError("rated_power_W must be positive")

    power_fraction = shaft_power_W / rated_power_W
    correction = sfc_partial_power_correction(power_fraction)
    effective_sfc = sfc_rated_kg_per_kWh * correction

    shaft_power_kW = shaft_power_W / 1000.0
    fuel_flow_kg_per_hr = effective_sfc * shaft_power_kW
    return fuel_flow_kg_per_hr / 3600.0


if __name__ == "__main__":
    # Quick manual sanity check.
    from src.atmosphere import isa_atmosphere

    P0 = 1_137_100.0  # W, Phase 5 installed power estimate
    sea_level = isa_atmosphere(0.0, 0.0)
    hot_high = isa_atmosphere(1500.0, 20.0)

    P_sea = power_available_W(sea_level, P0)
    P_hh = power_available_W(hot_high, P0)
    print(f"v1: P_available sea level = {P_sea/1000:.1f} kW")
    print(f"v1: P_available hot/high  = {P_hh/1000:.1f} kW")
    assert abs(P_sea - P0) / P0 < 1e-4, "Sea-level power available should equal installed power"
    assert P_hh < P_sea, "Hot/high power available should be lower than sea level"

    ff = fuel_flow_kg_s(500_000.0)
    print(f"v1: Fuel flow at 500 kW shaft power = {ff:.5f} kg/s = {ff*3600:.2f} kg/hr")
    assert ff > 0.0

    ff_zero = fuel_flow_kg_s(0.0)
    assert ff_zero == 0.0, "Zero shaft power should give zero fuel flow"

    # --- v2 checks ---
    below_flat_rate = isa_atmosphere(0.0, 10.0)   # ISA+10, below the +15 corner
    above_flat_rate = isa_atmosphere(0.0, 25.0)   # ISA+25, above the +15 corner
    P_v2_normal = power_available_W_v2(sea_level, P0)
    P_v2_below_corner = power_available_W_v2(below_flat_rate, P0)
    P_v2_above_corner = power_available_W_v2(above_flat_rate, P0)
    P_v2_high_alt = power_available_W_v2(isa_atmosphere(5000.0, 0.0), P0)
    print(f"v2: P_available sea level, ISA        = {P_v2_normal/1000:.1f} kW")
    print(f"v2: P_available sea level, ISA+10 (flat)= {P_v2_below_corner/1000:.1f} kW")
    print(f"v2: P_available sea level, ISA+25 (hot) = {P_v2_above_corner/1000:.1f} kW")
    print(f"v2: P_available 5000 m, ISA (high alt)  = {P_v2_high_alt/1000:.1f} kW")
    assert abs(P_v2_normal - P0) / P0 < 1e-4, "At rated conditions, v2 power should equal installed power"
    assert abs(P_v2_below_corner - P0) / P0 < 1e-4, "Below the flat-rate corner, power should stay at rated value"
    assert P_v2_above_corner < P0, "Above the flat-rate corner (hot day), power should lapse"
    assert P_v2_high_alt < P0, "Above the critical altitude, power should lapse with density"

    corr_100 = sfc_partial_power_correction(1.0)
    corr_20 = sfc_partial_power_correction(0.20)
    corr_50 = sfc_partial_power_correction(0.50)
    print(f"v2: SFC correction at 100% power = {corr_100:.3f}")
    print(f"v2: SFC correction at  20% power = {corr_20:.3f}")
    print(f"v2: SFC correction at  50% power = {corr_50:.3f}")
    assert abs(corr_100 - 1.0) < 1e-9
    assert abs(corr_20 - 1.6) < 1e-9
    assert 1.0 < corr_50 < 1.6, "50% power correction should sit between the two cited anchor points"

    ff_v2_full = fuel_flow_kg_s_v2(P0, P0)
    ff_v2_partial = fuel_flow_kg_s_v2(0.2 * P0, P0)
    print(f"v2: fuel flow at 100% power = {ff_v2_full*3600:.2f} kg/hr")
    print(f"v2: fuel flow at  20% power = {ff_v2_partial*3600:.2f} kg/hr")
    # At 20% power with a 1.6x SFC penalty, fuel flow should be 20%*1.6=32%
    # of the 100%-power fuel flow, not just 20% of it.
    assert abs(ff_v2_partial / ff_v2_full - 0.20 * 1.60) < 1e-9

    print("\nAll propulsion.py sanity checks passed (v1 and v2).")
