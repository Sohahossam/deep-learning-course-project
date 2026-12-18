import json
from pathlib import Path

from vessel_model import Vessel
from vessel_dynamics import VesselDynamics
from ukc_model import UKCModel
from maneuverability_model import ManeuverabilityModel


def main():
    vessel = Vessel()
    dynamics = VesselDynamics()
    ukc = UKCModel()
    maneuverability = ManeuverabilityModel()

    dynamic_results = dynamics.simulate()
    ukc_results = ukc.assess_risk()
    maneuver_results = maneuverability.assess_maneuverability()

    results = {
        "vessel": vessel.summary(),
        "dynamics": {
            "maximum_roll_degrees": round(
                float(abs(dynamic_results["roll"]).max()), 2
            ),
            "maximum_pitch_degrees": round(
                float(abs(dynamic_results["pitch"]).max()), 2
            ),
            "maximum_heave_meters": round(
                float(abs(dynamic_results["heave"]).max()), 2
            )
        },
        "under_keel_clearance": ukc_results,
        "maneuverability": maneuver_results,
        "validation_status": (
            "Prototype simulation only. "
            "Engineering calibration and benchmark validation are pending."
        )
    }

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "physics_model_results.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("PHYSICS MODELS SUMMARY")
    print("----------------------")
    print("All four models executed successfully.")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
