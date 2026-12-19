"""Illustrative constrained candidate screen, NOT a COLREGs navigator.

All risk scores and route inputs are synthetic unless supplied and validated.
No bathymetric datum, traffic dynamics, or certified maneuvering is modeled.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Candidate:
    name: str
    distance_nm: float
    speed_knots: float
    water_depth_m: float
    draft_m: float
    squat_m: float
    motion_allowance_m: float
    collision_risk: float  # dimensionless, assumed [0,1]
    uncertainty_risk: float  # dimensionless, assumed [0,1]


def screen(candidates, min_ukc_m=1.0, max_collision_risk=0.25,
           collision_weight=2.0, uncertainty_weight=1.0):
    """Return feasible candidates ranked by illustrative penalized travel time."""
    if min_ukc_m < 0 or max_collision_risk < 0 or max_collision_risk > 1:
        raise ValueError("Invalid safety screening thresholds")
    if collision_weight < 0 or uncertainty_weight < 0:
        raise ValueError("Weights must be nonnegative")
    out = []
    for c in candidates:
        vals = [c.distance_nm, c.speed_knots, c.water_depth_m, c.draft_m,
                c.squat_m, c.motion_allowance_m, c.collision_risk, c.uncertainty_risk]
        if not all(math.isfinite(x) for x in vals) or c.distance_nm < 0 or c.speed_knots <= 0 or any(x < 0 for x in vals[2:6]) or not (0 <= c.collision_risk <= 1 and 0 <= c.uncertainty_risk <= 1):
            raise ValueError("Invalid candidate data")
        ukc = c.water_depth_m - c.draft_m - c.squat_m - c.motion_allowance_m
        feasible = ukc >= min_ukc_m and c.collision_risk <= max_collision_risk
        travel_h = c.distance_nm / c.speed_knots
        score = travel_h + collision_weight*c.collision_risk + uncertainty_weight*c.uncertainty_risk
        out.append({"name": c.name, "ukc_m": round(ukc, 4), "travel_hours": round(travel_h, 4),
                    "score": round(score, 4), "feasible": feasible,
                    "rejection_reasons": (["UKC below threshold"] if ukc < min_ukc_m else []) +
                                         (["Collision risk above threshold"] if c.collision_risk > max_collision_risk else [])})
    return sorted(out, key=lambda x: (not x["feasible"], x["score"], x["name"]))
