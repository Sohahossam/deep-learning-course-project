import unittest
import numpy as np
from src.decision_support.calibration import conformal_radius, intervals, evaluate_intervals
from src.decision_support.route_screen import Candidate, screen

class CalibrationTests(unittest.TestCase):
    def test_quantile_finite_sample(self):
        self.assertEqual(conformal_radius([1,2,3,4,5,6,7,8,9], [0]*9, alpha=.2), 8.)
    def test_invalid_alpha(self):
        with self.assertRaises(ValueError): conformal_radius([1], [1], 0)
    def test_intervals(self):
        lo, hi = intervals([1, 4], 2)
        self.assertEqual(lo.tolist(), [0,2])
        self.assertEqual(hi.tolist(), [3,6])
        self.assertEqual(evaluate_intervals([1,5],lo,hi)['empirical_coverage'],1.0)

class RouteScreenTests(unittest.TestCase):
    def test_reject_unsafe(self):
        safe=Candidate('safe',10,5,30,20,1,1,.1,.1)
        unsafe=Candidate('unsafe',1,5,21,20,1,1,.4,.1)
        result=screen([unsafe,safe])
        self.assertEqual(result[0]['name'],'safe')
        self.assertFalse(result[1]['feasible'])
        self.assertEqual(len(result[1]['rejection_reasons']),2)
    def test_zero_speed_invalid(self):
        with self.assertRaises(ValueError):
            screen([Candidate('bad',1,0,30,20,1,1,.1,.1)])
    def test_no_feasible(self):
        x=Candidate('no',1,4,20,20,0,0,.9,.1)
        self.assertFalse(screen([x])[0]['feasible'])

if __name__=='__main__': unittest.main()
