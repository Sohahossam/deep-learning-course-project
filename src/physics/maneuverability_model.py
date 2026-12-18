from dataclasses import dataclass


@dataclass
class ManeuverabilityModel:
    vessel_length: float = 320.0
    speed_knots: float = 7.0

    # Illustrative assumptions, not calibrated vessel data
    deceleration: float = 0.02
    tactical_diameter_factor: float = 4.0

    def speed_mps(self):
        return self.speed_knots * 0.514444

    def stopping_distance(self):
        speed = self.speed_mps()

        if self.deceleration <= 0:
            raise ValueError("Deceleration must be positive.")

        return speed**2 / (2 * self.deceleration)

    def turning_diameter(self):
        return self.tactical_diameter_factor * self.vessel_length

    def turning_radius(self):
        return self.turning_diameter() / 2

    def assess_maneuverability(self):
        return {
            "speed_mps": self.speed_mps(),
            "stopping_distance": self.stopping_distance(),
            "turning_radius": self.turning_radius(),
            "turning_diameter": self.turning_diameter()
        }


if __name__ == "__main__":
    model = ManeuverabilityModel()
    results = model.assess_maneuverability()

    print("TANKER MANEUVERABILITY SIMULATION")
    print("---------------------------------")
    print(f"Speed: {results['speed_mps']:.2f} m/s")
    print(f"Estimated Stopping Distance: {results['stopping_distance']:.2f} m")
    print(f"Estimated Turning Radius: {results['turning_radius']:.2f} m")
    print(f"Estimated Turning Diameter: {results['turning_diameter']:.2f} m")
