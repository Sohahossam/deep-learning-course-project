# Person 3 - Maritime Engineering & Physics Modeling

## 1. Overview

This module provides a prototype physics-based simulation for an oil tanker.
It includes vessel properties, simplified vessel motions, under-keel clearance
(UKC), grounding risk assessment, and maneuverability estimates.

The current implementation is intended for research prototyping.
It is not a certified ship-navigation or safety system.

## 2. Vessel Physical Model

The benchmark tanker is represented using the following initial parameters:

| Parameter | Value |
|---|---:|
| Length | 320 m |
| Beam | 58 m |
| Draft | 20.8 m |
| Mass | 312,000,000 kg |
| Speed | 7 knots |
| Block coefficient | 0.82 |
| Water density | 1025 kg/m3 |

Displacement volume is estimated from mass and water density:

    Displacement volume = Mass / Water density

A simplified estimate of transverse metacentric height (GM) is also calculated
using the vessel dimensions and assumed KG.

These values are initial model assumptions. Actual stability assessment requires
reliable hydrostatic data, loading conditions, and verified KG values.

## 3. Vessel Motion Model

The prototype simulates three basic vessel motions:

- Roll: rotation around the longitudinal axis.
- Pitch: rotation around the transverse axis.
- Heave: vertical movement of the vessel.

The current implementation uses sinusoidal functions driven by an assumed
wave height and wave period.

The loading factor affects the simplified roll amplitude.

The model produces time-series outputs and maximum absolute motion values.

This is a conceptual motion model, not a validated seakeeping model.
It does not yet solve coupled vessel equations of motion or account for
measured wave spectra, current effects, or hydrodynamic coefficients.

## 4. Dynamic Under-Keel Clearance and Grounding Risk

Dynamic UKC is estimated by subtracting the vessel draft, estimated squat,
and downward wave movement from the available water depth.

    Dynamic UKC = Water depth - Draft - Squat - Downward wave motion

The prototype uses a simplified squat estimate:

    Squat = 0.01 * Block coefficient * Speed(knots)^2

The coefficient is illustrative and has not been calibrated against
experimental or full-scale vessel data.

The risk assessment compares the calculated UKC with zero and a configurable
safety margin:

- HIGH: UKC is zero or negative.
- WARNING: UKC is positive but below the configured safety margin.
- LOW: UKC is at or above the configured safety margin.

The current implementation does not yet include detailed channel geometry,
water-level variation, bank effects, or ship-to-ship hydrodynamic interaction.

## 5. Maneuverability Model

The prototype estimates stopping distance using a constant-deceleration model:

    Stopping distance = Speed^2 / (2 * Deceleration)

Speed is converted from knots to meters per second before calculation.

Turning diameter is estimated using an assumed tactical-diameter factor:

    Turning diameter = Factor * Vessel length

    Turning radius = Turning diameter / 2

The deceleration and turning factor are illustrative assumptions.
They must be replaced or calibrated using suitable maneuvering-test data.

## 6. Prototype Simulation Outputs

The current default simulation produced the following outputs:

| Output | Result |
|---|---:|
| Maximum roll | 3.00 degrees |
| Maximum pitch | 1.44 degrees |
| Maximum heave | 1.00 m |
| Estimated squat | 0.40 m |
| Dynamic UKC | 2.80 m |
| UKC assessment | LOW |
| Speed | 3.60 m/s |
| Estimated stopping distance | 324.20 m |
| Estimated turning radius | 640.00 m |
| Estimated turning diameter | 1280.00 m |
| Estimated GM | 10.12 m |

These are outputs from the current illustrative default parameters.
They are not measured vessel performance results.

## 7. Engineering Validation Plan

The next validation stage should include:

1. Compare vessel dimensions and hydrostatic properties with documented
   benchmark-vessel data.
2. Validate turning behavior against KVLCC2 maneuvering-test data,
   where suitable reference data are available.
3. Calibrate stopping-distance assumptions using appropriate vessel
   maneuvering data.
4. Compare squat estimates with recognized engineering methods and
   suitable shallow-water test data.
5. Test the model under different loading, speed, depth, and wave conditions.
6. Record parameter sources, units, errors, and limitations.

No experimental KVLCC2 validation has been completed by this prototype yet.

## 8. Current Limitations and Future Work

The current prototype does not yet implement:

- Coupled roll, pitch, and heave equations of motion.
- Calibrated hydrodynamic coefficients.
- Detailed current and wave-force modeling.
- Bank effects.
- Ship-to-ship hydrodynamic interactions.
- Loading-condition stability calculations using verified hydrostatic data.
- Validated stopping and turning performance.

These items require additional engineering data, model development,
and validation.

## 9. Conclusion

The Person 3 prototype establishes a modular starting point for tanker
physics, dynamic UKC, grounding-risk estimation, and maneuverability analysis.

All four modules execute and produce a combined JSON results file.
The outputs are preliminary simulation estimates. Engineering calibration
and benchmark validation remain necessary before the models can support
operational safety decisions.
