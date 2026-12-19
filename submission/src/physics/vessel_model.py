from dataclasses import dataclass
import math


@dataclass
class Vessel:
    """Basic physical properties of an oil tanker."""

    name: str = "Benchmark Oil Tanker"
    length: float = 320.0
    beam: float = 58.0
    draft: float = 20.8
    mass: float = 312_000_000.0
    speed: float = 7.0
    block_coefficient: float = 0.82
    kg: float = 18.0
    water_density: float = 1025.0

    def validate(self):
        if self.length <= 0 or self.beam <= 0 or self.draft <= 0:
            raise ValueError("Vessel dimensions must be positive.")

        if self.mass <= 0 or self.water_density <= 0:
            raise ValueError("Mass and water density must be positive.")

        if not 0 < self.block_coefficient <= 1:
            raise ValueError("Block coefficient must be between 0 and 1.")

        if self.speed < 0:
            raise ValueError("Speed cannot be negative.")

        if not 0 <= self.kg:
            raise ValueError("KG cannot be negative.")

    @property
    def displacement_volume(self):
        return self.mass / self.water_density

    @property
    def estimated_gm(self):
        """Simplified transverse metacentric height estimate."""
        volume = self.displacement_volume
        waterplane_inertia = self.length * self.beam**3 / 12
        bm = waterplane_inertia / volume
        kb = 0.53 * self.draft
        return kb + bm - self.kg

    def summary(self):
        self.validate()

        return {
            "Vessel": self.name,
            "Length (m)": self.length,
            "Beam (m)": self.beam,
            "Draft (m)": self.draft,
            "Mass (kg)": self.mass,
            "Speed (knots)": self.speed,
            "Displacement Volume (m3)": round(
                self.displacement_volume, 2
            ),
            "Estimated GM (m)": round(self.estimated_gm, 2),
        }


if __name__ == "__main__":
    tanker = Vessel()

    for key, value in tanker.summary().items():
        print(f"{key}: {value}")
