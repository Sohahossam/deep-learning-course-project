from dataclasses import dataclass

@dataclass
class UKCModel:
    water_depth: float = 25.0
    draft: float = 20.8
    speed_knots: float = 7.0
    block_coefficient: float = 0.82
    wave_height: float = 2.0
    squat_coefficient: float = 0.01
    safety_margin: float = 1.0

    def calculate_squat(self):
        return (
            self.squat_coefficient
            * self.block_coefficient
            * self.speed_knots**2
        )

    def calculate_ukc(self):
        squat = self.calculate_squat()
        wave_motion = self.wave_height / 2

        ukc = self.water_depth - self.draft - squat - wave_motion

        return squat, wave_motion, ukc

    def assess_risk(self):
        squat, wave_motion, ukc = self.calculate_ukc()

        if ukc <= 0:
            risk = "HIGH - Grounding risk"
        elif ukc < self.safety_margin:
            risk = "WARNING - Below safety margin"
        else:
            risk = "LOW - Sufficient clearance"

        return squat, wave_motion, ukc, risk


if __name__ == "__main__":
    model = UKCModel()
    squat, wave, ukc, risk = model.assess_risk()

    print("UNDER-KEEL CLEARANCE SIMULATION")
    print("--------------------------------")
    print(f"Estimated Squat: {squat:.2f} m")
    print(f"Downward Wave Motion: {wave:.2f} m")
    print(f"Dynamic UKC: {ukc:.2f} m")
    print(f"Grounding Assessment: {risk}")
