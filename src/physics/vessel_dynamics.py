import math
import numpy as np


class VesselDynamics:

    def __init__(self, wave_height=2.0, wave_period=8.0,
                 loading_factor=1.0):

        self.wave_height = wave_height
        self.wave_period = wave_period
        self.loading_factor = loading_factor

    def simulate(self, duration=60, dt=1):

        time = np.arange(0, duration + dt, dt)

        frequency = 2 * math.pi / self.wave_period
        amplitude = self.wave_height / 2

        roll = (
            3.0 * amplitude
            * np.sin(frequency * time)
            / self.loading_factor
        )

        pitch = (
            1.5 * amplitude
            * np.sin(frequency * time + 0.5)
        )

        heave = amplitude * np.sin(frequency * time)

        return {
            "time": time,
            "roll": roll,
            "pitch": pitch,
            "heave": heave
        }


if __name__ == "__main__":

    vessel = VesselDynamics()

    results = vessel.simulate()

    print("VESSEL DYNAMICS SIMULATION")
    print("--------------------------")
    print(f"Maximum Roll: {np.max(np.abs(results['roll'])):.2f} degrees")
    print(f"Maximum Pitch: {np.max(np.abs(results['pitch'])):.2f} degrees")
    print(f"Maximum Heave: {np.max(np.abs(results['heave'])):.2f} meters")
    print("Simulation completed successfully.")
