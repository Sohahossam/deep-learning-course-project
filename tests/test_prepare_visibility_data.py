import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AIS_MODULE_PATH = ROOT / "src" / "prepare_ais.py"
AIS_SPEC = importlib.util.spec_from_file_location("prepare_ais", AIS_MODULE_PATH)
ais_module = importlib.util.module_from_spec(AIS_SPEC)
sys.modules[AIS_SPEC.name] = ais_module
AIS_SPEC.loader.exec_module(ais_module)

MODULE_PATH = ROOT / "src" / "prepare_visibility_data.py"
SPEC = importlib.util.spec_from_file_location("prepare_visibility_data", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


class PrepareVisibilityDataTests(unittest.TestCase):
    def test_build_targets_does_not_bridge_hour_gaps(self):
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    ["2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z"],
                    utc=True,
                ),
                "visibility_m": [10000.0, 500.0],
            }
        )

        result = module.build_targets(frame)

        self.assertTrue(pd.isna(result.loc[0, "visibility_1h_m"]))
        self.assertTrue(pd.isna(result.loc[1, "visibility_1h_m"]))

    def test_build_targets_does_not_cross_split_boundaries(self):
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.date_range(
                    "2024-01-01T00:00:00Z", periods=3, freq="h"
                ),
                "visibility_m": [9000.0, 500.0, 700.0],
                "split": ["train", "validation", "validation"],
            }
        )

        result = module.build_targets(frame)

        self.assertTrue(pd.isna(result.loc[0, "visibility_1h_m"]))
        self.assertEqual(result.loc[1, "visibility_1h_m"], 700.0)
        self.assertTrue(pd.isna(result.loc[0, "low_visibility_1h"]))
        self.assertFalse(pd.isna(result.loc[0, "low_visibility_current"]))

    def test_missing_visibility_is_not_labeled_as_clear(self):
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    ["2024-01-01T00:00:00Z"], utc=True
                ),
                "visibility_m": [float("nan")],
            }
        )

        result = module.build_targets(frame)

        self.assertTrue(pd.isna(result.loc[0, "low_visibility_current"]))

    def test_ais_linear_reconstruction_recovers_straight_line(self):
        sparse = pd.DataFrame(
            {
                "subtrajectory_id": ["sub_1", "sub_1"],
                "sequence_index": [0, 2],
                "east_m": [0.0, 20.0],
                "north_m": [0.0, 20.0],
            }
        )
        complete = pd.DataFrame(
            {
                "subtrajectory_id": ["sub_1", "sub_1", "sub_1"],
                "sequence_index": [0, 1, 2],
                "east_m": [0.0, 10.0, 20.0],
                "north_m": [0.0, 10.0, 20.0],
            }
        )

        metrics = ais_module.reconstruction_metrics(sparse, complete)

        self.assertAlmostEqual(metrics["ADE_m"], 0.0)
        self.assertAlmostEqual(metrics["RMSE_m"], 0.0)

    def test_load_waverys_normalizes_timestamp_timezone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "waverys_hourly.csv"
            pd.DataFrame(
                {
                    "timestamp_utc": ["2015-01-01 21:00:00+00:00"],
                    "wave_hs_m": [2.06],
                }
            ).to_csv(path, index=False)
            result = module.load_waverys(Path(directory))

        self.assertTrue(str(result["timestamp_utc"].dtype).startswith("datetime64"))


if __name__ == "__main__":
    unittest.main()
