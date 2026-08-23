# Tiltrotor Milestone 1 — Rotor Design and Mission-Planning Foundations

Rotary-Wing Aerodynamics course project. This repository implements the
BEMT rotor-performance tool and (in later phases) the Mission Planner v1
required by the Milestone 1 brief.

## Status: PHASE 8 COMPLETE — ALL 8 MILESTONE PHASES IMPLEMENTED

Everything below describes what exists **right now**. This is the
final phase; remaining gaps are genuine data/scope limitations (real
Knight & Hefner experimental data, a real engine deck, a real fuselage
drag polar) rather than unimplemented functionality — see Sections 11-13.

**Phase 3 caveat:** the validation *framework* (CSV loader, error
metrics, plots) is complete and tested, but the real Knight & Hefner
experimental data is still missing (see Section 10) — running
`studies/validation.py` today correctly reports `DATA REQUIRED` and
exits without producing numbers. It has been verified end-to-end using
clearly-labeled *synthetic* dummy data (never real, never placed in
`data/validation/`) purely to confirm the code path itself works.

**Phase 5 design point:** medium-class (4500 kg) MEDEVAC twin-proprotor
tiltrotor, R=3.83 m, B=4, hover RPM≈509, trim collective≈22.0°, FM≈0.66,
feasible (no stall/Mach limit violations). This is a **notional
coursework design**, not any real aircraft — see
`config/aircraft.yaml` for every assumption's provenance and
`config/aircraft_derived.yaml` (generated, not hand-edited) for the
full derived numbers.

**Phase 6 highlights:** hover ceiling analysis found the design is
**power-limited to ~4939 kg at sea level** and **~4326 kg hot/high**
(1500 m, ISA+20) — the latter is *below* the 4500 kg design gross mass,
a genuine and useful finding, not an error (see Section 11). The forward-
flight envelope covers up to J=2.5 (~253 kt) with peak propulsive
efficiency ≈0.81 around 202 kt, proposed as the cruise point. Benchmarked
against two real, cited proprotors (XV-15, near-identical radius; V-22,
larger scale) — our FM (0.657) sits below both, consistent with the
Phase 5 airfoil/twist caveats already on record.

**Phase 7 highlights:** the mission planner completed a full round-trip
MEDEVAC demonstration mission (base → incident site → base, 80 km each
way, patient pickup) in ~48 min with 1258.6 kg of 1440 kg fuel
remaining — feasible with margin. A deliberately overloaded mission
(+2000 kg) correctly fails at the very first hover segment on
`STALL_LIMIT_EXCEEDED`, reported with the exact segment/time/altitude/
gross-weight/power numbers the brief asks for. Building this phase also
surfaced two genuine findings worth reporting: (1) a 5 m/s climb rate
leaves essentially **zero** installed-power margin at design gross
weight (<0.1% short) — the Phase 5 power margin was sized for hover,
not climb; (2) the BEMT solver's actuator-disk theory is **not reliably
solvable for true vertical descent** (trim exists only sporadically,
not continuously, across descent rates) — a real vortex-ring-state-like
limitation of simple momentum theory, not a bug, and the mission
planner works around it with a documented simplification (see Section
9/10).

**Phase 8 highlights:** replaced two Phase 7 placeholder assumptions
with better-grounded, cited models: (1) a flat-rated power-available
model (ISA+15°C corner point, [cited](https://en.wikipedia.org/wiki/Flat_rated))
with partial-power SFC correction (1.6x at 20% power, cited from a real
turboshaft characteristic curve); (2) a fuselage parasite-drag model
using a cited real UH-60 Black Hawk equivalent flat-plate area,
replacing the flat L/D=8 guess. **This grounded drag model turned out
to demand ~2.3x more cruise thrust than the old assumption** — re-running
the demonstration mission with it caused the previously-feasible mission
to fail (`POWER_LIMIT_EXCEEDED`) at the originally-chosen 78 m/s cruise
speed. Diagnosed the true feasible cruise limit (~72-73 m/s) by scanning,
and reduced the demo's cruise speed to 70 m/s — mission is feasible again
with a smaller (but real) margin. Also added the three parametric sweep
scripts the brief explicitly asks for (fuel-burn vs. weight, endurance
vs. takeoff weight, range vs. cruise speed) — the fuel-burn sweep
initially reported an incorrect "superlinear" trend claim that
contradicted its own printed data; fixed to report the actual observed
(sublinear, compound power+SFC-correction) trend instead.

## 1. Purpose

Develop a modular, transparent BEMT solver and mission-planning tool
for a twin-rotor tiltrotor aircraft, validated against a published
experimental rotor dataset, and used to size and evaluate a preliminary
rotor and aircraft design.

## 2. Installation

```bash
python3 -m venv venv
source venv/bin/activate        # (or venv\Scripts\activate on Windows)
pip install -r requirements.txt
```

## 3. Folder structure

```
tiltrotor_milestone1/
├── config/
│   ├── validation_rotor.yaml   # Knight & Hefner rotor config
│   ├── design_study.yaml       # Phase 4 sweep ranges (solidity/taper/twist)
│   ├── aircraft.yaml           # Phase 5 aircraft/rotor design REQUIREMENTS
│   ├── aircraft_derived.yaml   # Phase 5 DERIVED design (generated, not
│   │                             #   hand-edited -- rerun rotor_design.py)
│   ├── comparable_rotors.yaml  # Phase 6.3 cited reference data (XV-15, V-22)
│   └── mission.yaml            # Phase 7 mission planner assumptions (SFC,
│                                 #   reserve policy, wind, cruise L/D)
├── data/
│   ├── validation/              # DATA REQUIRED: experimental CSV (Phase 3)
│   └── airfoil/                 # (future) tiltrotor airfoil polar table
├── src/
│   ├── atmosphere.py            # ISA model
│   ├── geometry.py              # blade discretization, chord/twist
│   ├── airfoil.py                # Cl/Cd model dispatch
│   ├── losses.py                 # Prandtl tip loss
│   ├── bemt.py                   # inflow solver + integration
│   │                              #   (hover, climb/descent, axial fwd flight)
│   ├── limits.py                 # stall / tip-Mach / convergence checks
│   ├── performance.py            # propeller-convention coefficients, J, eta
│   ├── metrics.py                # RMSE / MAE / MAPE for validation
│   ├── propulsion.py             # power-available + fuel-flow models
│   │                              #   (Phase 7 v1 simple + Phase 8 v2 flat-rated)
│   ├── drag.py                   # Phase 8: cited flat-plate-area cruise drag
│   └── mission.py                # Phase 7: segment-based mission planner
├── studies/
│   ├── validation.py             # BEMT vs. Knight & Hefner (needs real data)
│   ├── study_utils.py            # shared sweep/plot machinery (Phase 4)
│   ├── solidity_study.py         # solidity (chord-scaling) sweep
│   ├── taper_study.py            # taper-ratio sweep
│   ├── twist_study.py            # linear-twist sweep
│   ├── rotor_design.py           # Phase 5: aircraft sizing + BEMT trim/feasibility
│   ├── hover_maps.py             # Phase 6.1: hover performance maps, hover ceiling
│   ├── forward_flight_maps.py    # Phase 6.2: axial fwd-flight maps, cruise point
│   ├── rotor_benchmarking.py     # Phase 6.3: comparison vs. XV-15/V-22
│   ├── fuel_burn_vs_weight.py    # Phase 8 / brief 7.2: fuel burn vs. gross weight
│   ├── endurance_vs_weight.py    # Phase 8 / brief 7.3: hover endurance vs. takeoff weight
│   └── range_vs_speed.py         # Phase 8 / brief 7.4: cruise range vs. cruise speed
├── missions/
│   └── example_mission.py        # Phase 7/8: feasible + deliberately infeasible
│                                   #   demonstration missions
├── plots/                        # PNGs/CSVs written by validation.py, the
│   │                              #   Phase 4/6/8 study scripts, and missions
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   ├── test_phase4.py
│   ├── test_phase5.py
│   ├── test_phase6.py
│   ├── test_phase7.py
│   └── test_phase8.py
├── app.py                        # Streamlit dashboard entry point
│                                   #   (run: streamlit run app.py)
├── streamlit_common.py           # shared helpers for the dashboard pages
├── pages/                        # Streamlit multipage dashboard
│   ├── 1_BEMT_Explorer.py        #   single-point BEMT solver, live blade plots
│   ├── 2_Design_Studies.py       #   interactive solidity/taper/twist sweeps
│   ├── 3_Aircraft_Design.py      #   interactive Phase 5 sizing, saves the design
│   ├── 4_Hover_Maps.py           #   interactive hover maps + hover ceiling
│   ├── 5_Forward_Flight.py       #   interactive forward-flight maps
│   ├── 6_Benchmarking.py         #   XV-15/V-22 comparison
│   ├── 7_Mission_Planner.py      #   build-your-own-mission UI
│   └── 8_Validation.py           #   upload a real experimental CSV, compare live
└── main.py                       # Phase 1+2 demo entry point
```

## 4. How to run the interactive dashboard

```bash
streamlit run app.py
```

Opens a browser-based dashboard (`http://localhost:8501`) with pages
for every phase: BEMT Explorer (single-point solver with live blade
distributions), Design Studies (interactive solidity/taper/twist
sweeps), Aircraft Design (adjust Phase 5 sizing requirements and
re-run live, with a **Save** button that writes
`config/aircraft_derived.yaml`), Hover Maps, Forward Flight, comparable-rotor
Benchmarking, an interactive Mission Planner (build your own mission
segment by segment, or load the feasible/infeasible examples), and
Validation (upload a real experimental CSV and see the comparison
live). Nothing on the dashboard is pre-baked — every number is computed
by the same `src/`/`studies/` code used from the command line.

**Run `studies/rotor_design.py` (or use the Aircraft Design page's
Save button) at least once first** — the Hover Maps, Forward Flight,
Benchmarking, and Mission Planner pages all read
`config/aircraft_derived.yaml`, and will show a clear warning + stop
if it doesn't exist yet.

## 5. How to run the BEMT solver (command line)

```bash
python main.py
```

This loads `config/validation_rotor.yaml` and runs:
1. A hover solve at the mid-point of the configured collective range,
   printing thrust, torque, power, CT/CQ/CP, figure of merit, and a
   `LimitsReport` (stall / tip-Mach / convergence).
2. An axial forward-flight (propeller mode) solve at the
   `forward_flight_demo` operating point in the config, printing the
   same quantities plus advance ratio J, propeller-convention CT/CP,
   propulsive efficiency, and its own `LimitsReport`.

Each module also has a small built-in self-check runnable directly, e.g.:
```bash
python -m src.atmosphere
python -m src.geometry
python -m src.airfoil
python -m src.losses
python -m src.bemt          # hover + axial forward flight
python -m src.limits         # stall / Mach / convergence check demos
python -m src.performance    # propeller-coefficient conversion cross-checks
```

## 6. How to run tests

```bash
pytest tests/test_phase1.py -v
pytest tests/test_phase2.py -v
pytest tests/test_phase3.py -v
pytest tests/test_phase4.py -v
```

`test_phase1.py` (17 tests): ISA atmosphere sanity/limits, blade
geometry discretization and chord/twist, the Knight & Hefner airfoil
model and its dispatch, Prandtl tip-loss bounds and tip behaviour, and
BEMT hover sanity checks.

`test_phase2.py` (17 tests): hover/axial-flight equivalence, physical
sanity of propulsive efficiency and thrust trends with forward speed,
the stall/Mach/convergence checks in `limits.py`, and the
propeller-coefficient conversions in `performance.py`.

`test_phase3.py` (13 tests): RMSE/MAE/MAPE metric correctness, the
validation CSV loader (including its `DATA REQUIRED` error path and
the FM-derivation transformation), and the full validation pipeline
using **synthetic, clearly-labeled, non-real** dummy data.

`test_phase4.py` (13 tests): the shared sweep/plot utility, and each
design-variable study's geometry-building function — including a
regression test for a sign-convention bug (see Section 11) caught while
building the twist study.

`test_phase5.py` (12 tests): mass-breakdown closure, rotor-sizing
formulas (disk loading, tip Mach, taper, solidity) matching their
targets, the BEMT trim-collective root-find, hover-point feasibility,
and a regression test for a numpy-scalar YAML-serialization bug (see
Section 11) caught while building `rotor_design.py`.

`test_phase6.py` (13 tests): hover-sweep monotonicity and altitude
sensitivity, the `max_hover_gross_weight` power/stall-limiting logic
(including a cleanup of dead/confusing code found while building it),
forward-flight sweep monotonicity and advance-ratio scaling, and the
benchmarking module's metric calculations against hand-computed values
— including a regression check that V-22 solidity is deliberately left
unreported rather than derived from an ambiguous source.

`test_phase7.py` (18 tests): the propulsion model's power-lapse and
fuel-flow formulas, the mission planner's per-segment-type flight
condition logic (including a regression test for the documented
descent simplification), mass continuity and monotonic fuel burn over
a mission, payload-pickup mass updates, and both a fuel-exhaustion and
an overload failure case terminating cleanly with the correct reported
constraint.

`test_phase8.py` (21 tests): the flat-rated power-available model's
behavior at/above the flat-rating corner point and critical altitude,
the partial-power SFC correction against its two cited anchor points,
the flat-plate drag model against a hand calculation, a regression test
confirming the flat-plate drag model demands more thrust than the old
L/D assumption at cruise-relevant speeds (the root cause of a
demonstration-mission failure caught while building this phase), and
sanity checks on the three parametric sweep scripts.

## 7. How to run the validation and design-variable studies

```bash
python studies/validation.py       # needs real experimental data -- see Section 10
python studies/solidity_study.py
python studies/taper_study.py
python studies/twist_study.py
python studies/rotor_design.py     # Phase 5: aircraft/rotor sizing + BEMT trim
python studies/hover_maps.py       # Phase 6.1: hover maps + hover ceiling
python studies/forward_flight_maps.py  # Phase 6.2: fwd-flight maps + cruise point
python studies/rotor_benchmarking.py   # Phase 6.3: comparison vs. XV-15/V-22
python studies/fuel_burn_vs_weight.py  # Phase 8 / brief 7.2
python studies/endurance_vs_weight.py  # Phase 8 / brief 7.3
python studies/range_vs_speed.py       # Phase 8 / brief 7.4
python missions/example_mission.py     # Phase 7/8: feasible + infeasible missions
```

Each design-variable study prints a results table to the console and
writes three PNGs to `plots/` (thrust, power, and thrust/power ratio
vs. the swept variable). `config/design_study.yaml` holds the swept
ranges and the shared (placeholder) operating point — see the
`[PLACEHOLDER]`/`[REQUIRED]` tags in that file.

`rotor_design.py` reads the design requirements/assumptions from
`config/aircraft.yaml`, derives the rotor geometry and RPM schedule
from them, finds the BEMT trim collective for the design hover thrust,
checks stall/Mach/convergence feasibility, prints the full rotor design
table and rationale discussion (brief Sections 5.4/5.5), and writes the
derived numbers to `config/aircraft_derived.yaml` (generated — do not
hand-edit; rerun the script to regenerate it).

`hover_maps.py`, `forward_flight_maps.py`, `rotor_benchmarking.py`, and
`missions/example_mission.py` all consume `config/aircraft_derived.yaml`,
so run `rotor_design.py` first if it doesn't exist yet. `hover_maps.py`
sweeps collective at sea-level and hot/high (1500 m, ISA+20) conditions
and reports the power- and stall-limited maximum hover gross weight at
each. `forward_flight_maps.py` sweeps collective at five advance ratios
(J=0.5–2.5) and proposes a cruise operating point at the
highest-efficiency feasible combination. `rotor_benchmarking.py`
compares the design against cited XV-15/V-22 reference data in
`config/comparable_rotors.yaml`. `missions/example_mission.py` runs a
feasible round-trip MEDEVAC mission and a deliberately overloaded one,
writing CSV logs and 2x2 profile plots (altitude/mass/fuel/power vs.
time) to `plots/`.

## 8. Configuration files

`config/validation_rotor.yaml` holds every parameter for the validation
rotor, each tagged with its provenance:
- `[BRIEF]` — taken directly from the project brief
- `[ASSUMPTION]` — a PROJECT ASSUMPTION, not given by the brief (must be
  justified in the report)
- `[REQUIRED]` — a placeholder; DATA REQUIRED before results are
  meaningful (see Section 10 below)

Phase 2 adds two new sections: `mach_limit.mach_max` (a configurable
PROJECT ASSUMPTION Mach limit used by `limits.py`) and
`forward_flight_demo` (placeholder V/collective for the `main.py` demo
point — not a real cruise condition).

`config/design_study.yaml` (Phase 4) holds the swept ranges for the
solidity/taper/twist studies plus a shared placeholder operating point
(RPM, collective) — the baseline geometry itself is taken from
`validation_rotor.yaml` so there's one source of truth for it.

`config/aircraft.yaml` (Phase 5) holds the aircraft/rotor design
**requirements and assumptions** (mass targets, disk loading, blade
count, taper/twist choices, RPM schedule) each tagged `[USER]`
(elicited from you), `[ASSUMPTION]`, or `[REFERENCE]` (grounded in a
cited external source — see the file for URLs). `config/aircraft_derived.yaml`
is the **generated** output of `studies/rotor_design.py` — the actual
sized geometry, RPM, trim collective, and power estimate — and should
never be hand-edited.

## 9. Expected outputs (Phase 1)

Running `main.py` prints a hover solution summary to the console. No
plots or files are generated yet — plotting is added in Phase 3+
alongside the validation and design-study scripts.

## 10. DATA REQUIRED — must be supplied before results are meaningful

1. **Test RPM** for the Knight & Hefner validation rotor (not in the brief).
2. **Collective pitch range** tested (not in the brief).
3. **Experimental CT/CQ/CP/FM data** — see `data/validation/README.md`
   for the exact CSV format needed for Phase 3 validation.
4. **Choice of blade number** B ∈ {2,3,4,5} for the validation rotor
   (currently defaulted to 2 in the config, purely so the code runs).

## 11. Assumptions (Phase 1-8)

- Validation rotor blade is **untwisted and rectangular** (constant
  chord) — twist/taper not specified in the brief. `PROJECT ASSUMPTION`.
- Stall is reported against a **configurable** `alpha_stall_deg = 12°`
  threshold — not a validated stall angle for the linear Knight &
  Hefner Cl model, which has no built-in stall behaviour.
  `PROJECT ASSUMPTION`.
- Tip/local Mach limit is a **configurable** `mach_max = 0.85` —
  a conventional drag-divergence guideline, not specified in the brief.
  `PROJECT ASSUMPTION`.
- Root loss is **not applied** (permitted explicitly by the brief).
- Compressibility corrections are **not applied** to the airfoil model
  in Phase 1/2 (incompressible thin-airfoil-theory source data). Mach
  number is only *reported*, never used to correct Cl/Cd.
- Validation-rotor test condition assumed **sea-level standard day**
  (Knight & Hefner static thrust tests). `PROJECT ASSUMPTION`.
- Axial forward flight is treated as **axisymmetric** (rotor axis
  aligned with the freestream, per brief Task 7) — no azimuthal
  blade-element variation. This matches the brief's stated scope for
  the tiltrotor's propeller-mode assessment; edgewise (helicopter-mode)
  forward flight is out of scope and NOT implemented.
- Descent (`V_axial < 0`) is **not validated** for vortex-ring-state —
  see Section 12.
- Design-variable studies (Phase 4) hold collective and RPM **fixed**
  across each sweep (i.e. the rotor is NOT re-trimmed to constant
  thrust as the geometry changes) — this isolates the geometric
  variable's effect but means, e.g., the twist study's most
  washed-out case shows declining/negative thrust as a direct
  consequence of not re-trimming, not a solver artifact. Discussed
  explicitly in each script's printed output.
- Solidity is varied by **scaling chord** at fixed blade number, not by
  varying blade number directly — see the discussion note printed by
  `solidity_study.py` for the reasoning and the brief-permitted
  alternative.
- **Aircraft role/weight-class/blade-count** (Phase 5) were elicited
  from the user, not invented: MEDEVAC, medium class (4500 kg gross,
  mid-point of the selected 3000-5000 kg band), B=4.
- **Disk loading (10 lb/ft²)** and **CT/σ target (0.12)** are grounded
  in cited external sources (a rescue/MEDEVAC-oriented tiltrotor concept
  study and a NASA/VFS scaled proprotor test article respectively — see
  `config/aircraft.yaml` for URLs), not invented or attributed to a
  specific real aircraft's published spec.
- **Mass breakdown** (empty-mass fraction 0.58, payload 450 kg) and
  **RPM/power margins** (cruise RPM 80% of hover, 5% drivetrain loss,
  1.15x installed-power margin) are `PROJECT ASSUMPTION`s using
  representative order-of-magnitude values, not published data for any
  real aircraft.
- **Taper ratio (0.8)** was chosen for conventional structural/tip-stall
  reasons, explicitly NOT because of the Phase 4 `taper_study.py` FM
  trend (that sweep held collective, not thrust, fixed — see the
  discussion note `rotor_design.py` prints for why that trend doesn't
  transfer directly to a taper-ratio design choice).
- **Twist (-12° tip, hover-biased)** is a compromise; real proprotors
  typically use much larger built-in twist to serve both hover and
  high-advance-ratio cruise, which is outside this Milestone's
  single-hover-trim-point scope.
- **Hot/high hover condition (1500 m, ISA+20)** used in `hover_maps.py`
  is a representative rotorcraft performance-guarantee-style condition,
  not a specific published requirement for any real MEDEVAC operation.
- **Comparable-rotor benchmarking (Phase 6.3)** uses real, cited XV-15
  and V-22 figures (`config/comparable_rotors.yaml`) — every number
  there is tagged `[CITED]` (direct from a source) or `[DERIVED]`
  (computed by us from cited raw data, formula shown). V-22 solidity
  was deliberately left unreported rather than derived from an
  ambiguous spec-sheet field that gave two ~3x-different answers
  depending on interpretation — see that file's `notes` field.
- **Cruise thrust model (Phase 7)**: this project has no fuselage drag
  polar for the notional aircraft (genuinely DATA REQUIRED for a real
  design — not published data we could look up, since the aircraft
  isn't real). Cruise segments instead assume total thrust = weight /
  (L/D), with **L/D=8** a representative order-of-magnitude
  `PROJECT ASSUMPTION` for a turboprop-class airframe, not derived
  from this aircraft's actual geometry.
- **SFC = 0.279 kg/kWh** (`config/mission.yaml`) is `[REFERENCE]`,
  grounded in the real LHTEC T800 turboshaft (~1166 kW rated, closely
  matching this aircraft's ~1137 kW installed-power estimate) — not
  invented, but also not a guarantee this specific engine would be
  selected.
- **Reserve fuel policy** (20% of total fuel load) is a simplification
  of the common rotorcraft practice of carrying a fixed-TIME reserve
  (e.g. 20 minutes); a true time-based reserve would need iterating
  against the mass-dependent loiter fuel flow, deferred beyond this
  Milestone.
- **Power-available lapse model** (`src/propulsion.py`) uses a simple
  linear-with-density lapse — real turboshafts are often flat-rated to
  hold constant power up to some altitude/temperature and decline
  faster above that. `PROJECT ASSUMPTION`, clearly flagged as not a
  real engine deck.
- **Descent segments (Phase 7)** use a documented simplification: BEMT
  trim is computed at V_axial=0 (hover-equivalent power), while
  altitude is still decremented at the segment's real descent rate.
  This was adopted after diagnosing that the BEMT solver's true
  negative-V_axial trim search only succeeds SPORADICALLY across
  descent rates (not a continuous feasible band) — a genuine
  vortex-ring-state-like breakdown of simple actuator-disk momentum
  theory, not a bug to be silently patched around.
- **Flat-rated power model (Phase 8)**: ISA+15°C corner-point threshold
  is `[REFERENCE]` (cited); the critical altitude (3000 m) and hot-day
  lapse rate (-3%/°C beyond the corner) are `PROJECT ASSUMPTION`s —
  real values require the specific engine's performance deck (DATA
  REQUIRED, not available for this notional aircraft).
- **Partial-power SFC correction (Phase 8)** is a straight-line
  interpolation/extrapolation between exactly TWO cited anchor points
  (100% power → 1.0x, 20% power → 1.6x) from a real turboshaft
  characteristic curve — not a validated full-range SFC curve.
- **Flat-plate cruise drag model (Phase 8)** uses a real, cited UH-60L
  Black Hawk equivalent flat-plate area (3.255 m²) applied DIRECTLY
  (not scaled to this aircraft's size) — an order-of-magnitude anchor,
  not a validated value for this ~2x-lighter tiltrotor. This model
  replaced the Phase 7 flat L/D=8 guess as the default in `run_mission`
  (`drag_model="flat_plate"`); the old model is kept for comparison via
  `drag_model="L_over_D"`.
- **Cruise speed was revised from 78 to 70 m/s** after the Phase 8 drag
  model showed the true max feasible cruise speed at this design's
  installed power is only ~72-73 m/s, not the ~78 m/s originally
  estimated in Phase 6.2 using the optimistic L/D=8 assumption.

## 12. Known limitations (Phase 1-8)

- No azimuthal blade-element loop — only axisymmetric axial flow
  (hover, climb/descent, axial forward flight) is modeled. Edgewise
  forward flight is out of scope per the brief.
- Actuator-disk momentum theory becomes invalid in the vortex-ring-state
  descent regime; `solve_rotor_axial_flow` does not detect or guard
  against this — negative `V_axial` results should not be trusted
  without independent justification.
- No validation, design-variable studies, aircraft definition,
  performance maps, or mission planner yet — see Section 13.
- Root-finding solver (`brentq`) is used first; a relaxed fixed-point
  fallback exists for robustness but has not yet been stress-tested at
  extreme operating points (very high/low collective, very low RPM).
- `FM` (figure of merit) is only physically meaningful in hover; it is
  still computed generically for any `V_axial`, but callers doing
  forward-flight studies should use `eta_propulsive` instead.
- **No real validation result exists yet** — `studies/validation.py`
  is fully implemented and tested against synthetic data, but produces
  no numbers against real Knight & Hefner data until that data is
  supplied (Section 10).
- MAPE (`src/metrics.py`) is implemented but intentionally NOT used in
  `validation.py`'s reported metrics, since CT/CP can sit close to zero
  over part of a collective sweep, where MAPE becomes unstable/
  misleading (see the function's own docstring) — only RMSE and MAE are
  reported, satisfying the brief's "at least two metrics" with the two
  that are well-behaved here.
- The Phase 5 design point achieves **FM≈0.66**, lower than the ~0.78-0.81
  typical of real proprotors per general literature — a direct
  consequence of using the simplistic linear Knight & Hefner airfoil
  model (not a real proprotor airfoil polar) and an untuned single-point
  twist/taper choice, not a fundamentally flawed sizing method.
- The Phase 5 **power estimate is preliminary** — a flat margin factor
  (1.15x) and drivetrain efficiency (0.95), not a real engine-deck-based
  power-available model. That is explicitly deferred to `propulsion.py`
  in a later phase.
- Phase 5 sizing uses a **single sea-level-standard hover design point**;
  a real design would also check hover ceiling at a hot/high altitude
  condition (now addressed in Phase 6's `hover_maps.py` — sea level and
  1500m/ISA+20 are both swept there).
- **Hover ceiling / max gross weight (Phase 6.1)** is computed against
  the Phase 5 preliminary installed-power estimate (flat margin factor,
  not a real engine deck — see Phase 5 limitations above); a real
  power-available model (deferred to `propulsion.py`) would change
  these numbers.
- **Forward-flight maps (Phase 6.2)** search a single collective per
  advance ratio for the best EFFICIENCY point, not a full trim solution
  (a real aircraft also needs the fuselage/wing drag and trim state to
  pick an actual cruise point — this only characterizes the rotor's own
  capability).
- **Comparable-rotor benchmarking (Phase 6.3)** compares only the
  metrics with an unambiguous cited source; V-22 solidity and disk
  loading were NOT computed, since the only available spec-sheet field
  was ambiguous (see Section 11) — a more complete benchmark would need
  better-sourced V-22 data.
- **Mission planner (Phase 7) quasi-steady assumption**: climb/descent/
  cruise segments assume constant-rate, unaccelerated flight —
  transient acceleration/deceleration is not modeled (a standard
  Milestone 1 simplification, stated explicitly rather than silently
  assumed).
- **No fuselage drag polar** exists for this notional aircraft — cruise
  thrust is estimated via an assumed L/D=8, not a real drag build-up.
  This is the single biggest fidelity gap in the mission planner's
  cruise-segment numbers.
- **Descent power is approximated as hover power** (see Section 11) —
  real descent (autorotative or partial-power) typically needs LESS
  power than hover at the same weight, so mission fuel burn during
  descent segments is likely somewhat conservative (overestimated).
- **5 m/s climb rate is only marginally infeasible** at this design's
  installed power (found while building the mission demo — see Section
  11); the demonstration mission uses 4 m/s instead. A real design
  would revisit the Phase 5 installed-power margin (currently sized
  from hover power alone) to guarantee climb performance explicitly.
- The Phase 7 power-available and SFC models are preliminary (Section
  11) — a real engine selection would use a manufacturer performance
  deck. Phase 8 improved these (flat rating, partial-power SFC) but
  they are STILL simplified, not a real engine deck — the critical
  altitude and hot-day lapse rate remain `PROJECT ASSUMPTION`s.
- **No real fuselage/wing drag polar exists** — the Phase 8 flat-plate
  model is a real, cited data point (UH-60) applied unscaled to a
  different, lighter aircraft class. This is the single biggest
  fidelity gap remaining in the mission planner's cruise numbers, and
  materially changes results (see Section 11's cruise-speed revision).
- **Wing lift is not modeled** — cruise thrust is set equal to parasite
  drag only; a real tiltrotor's wing carries most of the weight in
  airplane mode, and its induced drag is not accounted for here.
- The three parametric sweep scripts (Section 7, brief 7.2-7.4) use
  simplifying assumptions consistent with the rest of this Milestone:
  fuel-burn/endurance sweeps assume fuel flow at the INITIAL swept
  weight stays constant over the hover (does not account for the
  aircraft getting lighter as fuel burns); range assumes a constant
  cruise speed and altitude throughout, with no climb/descent fuel
  included.

## 13. Next steps (beyond this Milestone's scope)

- Phase 3 (completion): supply the real Knight & Hefner experimental
  CSV and real RPM/collective test conditions (Section 10), then rerun
  `studies/validation.py` for a real result and write the "Observations
  and model limitations" discussion (brief Section 3.4).
- A real engine-deck-quality propulsion model (replacing Phase 8's
  flat-rating/SFC-correction approximations), a real fuselage/wing
  drag and lift model (replacing the unscaled UH-60 flat-plate
  proxy), and a consolidated references file for the final report.

## 14. Mapping from code to report sections

| Report section | Code | Notes |
|---|---|---|
| 1.1 Physics assumptions | `src/bemt.py`, `src/losses.py` module docstrings | BEMT/Prandtl-loss physics explained in comments |
| 1.2 Environmental assumptions | `src/atmosphere.py` | ISA model, offset-day convention |
| 1.3 Vehicle/propulsion assumptions | `config/aircraft.yaml`, `src/propulsion.py` | every value tagged by provenance |
| 2.1 Rotor Performance Estimator flow | `src/bemt.py`, `src/limits.py` | inflow iteration → integration → limits |
| 2.2 Mission Planner flow | `src/mission.py` | segment loop → BEMT trim → feasibility → fuel/mass update |
| 3. Validation | `studies/validation.py`, `data/validation/` | framework complete; real data still required (Section 10) |
| 4.1 Solidity/blade-number | `studies/solidity_study.py` | |
| 4.2 Taper ratio | `studies/taper_study.py` | |
| 4.3 Twist | `studies/twist_study.py` | |
| 5.1-5.3 Aircraft definition, mass, requirements | `config/aircraft.yaml` | |
| 5.4 Rotor design table | `studies/rotor_design.py` printed table + `config/aircraft_derived.yaml` | |
| 5.5 Design rationale | `studies/rotor_design.py`'s printed DISCUSSION NOTE | |
| 6.1 Hover performance maps | `studies/hover_maps.py` | thrust/torque/power/AoA maps, hover ceiling |
| 6.2 Forward-flight performance maps | `studies/forward_flight_maps.py` | CT/CP/eta/AoA maps, cruise point |
| 6.3 Comparable-rotor benchmarking | `studies/rotor_benchmarking.py`, `config/comparable_rotors.yaml` | XV-15/V-22, all cited |
| 7.1 Mission-planner implementation verification | `tests/test_phase7.py` | mass continuity, feasibility checks tested |
| 7.2-7.4 Fuel/endurance/range plots | `studies/fuel_burn_vs_weight.py`, `studies/endurance_vs_weight.py`, `studies/range_vs_speed.py` | all three implemented as standalone parametric sweeps (Phase 8) |
| 7.5 Overall design observations | README Sections 9-10 | assumptions/limitations compiled there |
| 8.1 Code organization | this README, `requirements.txt` | |
| 8.2 References | inline `[REFERENCE]`/`[CITED]` tags throughout `config/*.yaml` and module docstrings | no separate consolidated references file yet — worth compiling into one for the final report |

## 15. Data and assumptions summary (for quick reference)

**DATA REQUIRED (not fabricated, still missing):**
- Real Knight & Hefner RPM, collective range, and experimental CT/CQ/CP/FM data
- A real fuselage drag polar for the notional aircraft (cruise thrust currently uses an assumed L/D)
- A real proprotor airfoil polar (currently using the linear Knight & Hefner model for the designed aircraft too)

**Grounded in cited external sources ([REFERENCE]):** disk loading target, CT/σ target, XV-15/V-22 benchmarking data, SFC — all with URLs in the relevant config files.

**PROJECT ASSUMPTIONs (ours, not published data):** mass breakdown fractions, taper/twist choices, RPM schedule fractions, power margins, reserve fuel policy, hot/high condition, cruise L/D — all tagged and justified in `config/aircraft.yaml` and `config/mission.yaml`.

