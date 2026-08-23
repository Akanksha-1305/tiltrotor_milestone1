# Validation data -- DATA REQUIRED

This folder must contain the digitized experimental results from:

> Knight, M., & Hefner, R. A. (1937). *Static Thrust Analysis of the
> Lifting Airscrew.* (as cited in the project brief)

**No experimental data is included in this repository.** Nothing has
been fabricated in its place. The Phase 3 validation script
(`studies/validation.py`, not yet implemented) will look for a file:

```
data/validation/knight_hefner_experiment.csv
```

with exactly these columns:

```
collective_deg, CT_exp, CQ_exp, CP_exp, FM_exp
```

- `collective_deg`: collective pitch angle tested, degrees
- `CT_exp`: experimental thrust coefficient
- `CQ_exp`: experimental torque coefficient (omit/leave blank if the
  source reports power coefficient instead of torque coefficient)
- `CP_exp`: experimental power coefficient
- `FM_exp`: experimental figure of merit (if not directly reported,
  it can be computed from CT_exp and CP_exp using
  FM = CT_exp^1.5 / (sqrt(2) * CP_exp) -- but this substitution should
  be recorded in the report as a documented transformation, per the
  brief's Section 3.1 requirement "any transformations required to
  reconcile coefficient definitions").

## Action required

1. Obtain the original Knight & Hefner (1937) NACA report figures
   (or a reproduction of them from a textbook/course reference).
2. Digitize the thrust/torque/power vs. collective (or blade angle)
   curves at the operating condition(s) matching `config/validation_rotor.yaml`.
3. Save as `knight_hefner_experiment.csv` in this folder, matching the
   column format above.
4. Update `config/validation_rotor.yaml`'s `operating_point` section
   (RPM and collective range) to match the actual conditions the
   digitized data corresponds to -- the current values there are
   placeholders only.
