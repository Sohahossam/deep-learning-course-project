"""Synthetic smoke demo; not a measured maritime safety experiment."""
import json
from pathlib import Path
from src.decision_support.route_screen import Candidate, screen
from src.decision_support.calibration import conformal_radius, intervals, evaluate_intervals


def main():
    # Deliberately synthetic data, not calibrated sensor measurements.
    candidates = [Candidate('short_shallow', 8, 8, 22, 20, 0.8, 0.6, .12, .3),
                  Candidate('deeper_detour', 11, 7, 29, 20, 0.8, 0.6, .08, .2),
                  Candidate('traffic_hotspot', 9, 7, 30, 20, 0.8, 0.6, .6, .1)]
    ranked = screen(candidates)
    y_cal = [500, 800, 1200, 2000, 3000, 4500, 7000, 9000, 10000, 12000]
    p_cal = [600, 900, 1000, 2100, 3300, 4200, 7200, 8800, 9800, 11700]
    radius = conformal_radius(y_cal, p_cal, alpha=.2)
    lower, upper = intervals([700, 2500, 6000], radius)
    out = {'data_type':'synthetic illustration; not measured model performance',
           'route_screen': ranked, 'calibration_radius_m': radius,
           'illustrative_intervals_m': list(zip(lower.tolist(), upper.tolist()))}
    dest=Path('results/prototype_demo.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__ == '__main__': main()
