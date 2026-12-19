import unittest
from src.physics.ukc_model import UKCModel
from src.physics.vessel_model import Vessel
from src.physics.maneuverability_model import ManeuverabilityModel


class EngineeringChecks(unittest.TestCase):
    def test_reference(self):
        squat, motion, clearance = UKCModel().calculate_ukc()
        self.assertAlmostEqual(squat, 0.4018)
        self.assertAlmostEqual(clearance, 2.7982)

    def test_depth_and_draft_offset(self):
        self.assertAlmostEqual(UKCModel(26,21.8).calculate_ukc()[2], 2.7982)

    def test_speed_squared(self):
        self.assertAlmostEqual(UKCModel(speed_knots=14).calculate_squat(), 4 * 0.4018)

    def test_heave_deducted_once(self):
        calm = UKCModel(wave_height=0).calculate_ukc()[2]
        self.assertAlmostEqual(calm - UKCModel(wave_height=4).calculate_ukc()[2], 2)

    def test_displacement(self):
        self.assertAlmostEqual(Vessel().displacement_volume * 1025, 312_000_000)

    def test_constant_braking(self):
        actual = ManeuverabilityModel(speed_knots=7).stopping_distance()
        self.assertAlmostEqual(actual, 324.2, delta=0.05)
