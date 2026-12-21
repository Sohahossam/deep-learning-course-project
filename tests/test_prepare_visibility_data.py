import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AIS_MODULE_PATH = ROOT / "src" / "prepare_ais.py"
AIS_SPEC = importlib.util.spec_from_file_location("prepare_ais", AIS_MODULE_PATH)
ais_module = importlib.util.module_from_spec(AIS_SPEC)
sys.modules[AIS_SPEC.name] = ais_module
AIS_SPEC.loader.exec_module(ais_module)

FORECAST_MODULE_PATH = ROOT / "src" / "train_forecasters.py"
FORECAST_SPEC = importlib.util.spec_from_file_location(
    "train_forecasters", FORECAST_MODULE_PATH
)
forecast_module = importlib.util.module_from_spec(FORECAST_SPEC)
sys.modules[FORECAST_SPEC.name] = forecast_module
FORECAST_SPEC.loader.exec_module(forecast_module)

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

    def test_hourly_forecast_windows_do_not_bridge_gaps_or_splits(self):
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    [
                        "2024-01-01T00:00:00Z",
                        "2024-01-01T01:00:00Z",
                        "2024-01-01T03:00:00Z",
                        "2024-01-01T04:00:00Z",
                    ],
                    utc=True,
                ),
                "split": ["train", "train", "train", "validation"],
            }
        )
        features = np.arange(4, dtype=np.float32).reshape(-1, 1)
        targets = np.arange(4, dtype=np.float32).reshape(-1, 1)

        samples = forecast_module.make_hourly_samples(
            frame, features, targets, input_steps=2
        )

        self.assertEqual(len(samples["train"][0]), 1)
        self.assertEqual(samples["train"][0][0, :, 0].tolist(), [0.0, 1.0])
        self.assertEqual(len(samples["validation"][0]), 0)

    def test_wave_forecast_samples_use_two_future_steps(self):
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.date_range(
                    "2024-01-01T00:00:00Z", periods=5, freq="3h"
                ),
                "split": ["train"] * 5,
            }
        )
        features = np.arange(10, dtype=np.float32).reshape(5, 2)
        targets = np.arange(20, dtype=np.float32).reshape(5, 4)

        samples = forecast_module.make_wave_samples(
            frame, features, targets, input_steps=2, horizon_steps=(1, 2)
        )

        self.assertEqual(samples["train"][0].shape, (2, 2, 2))
        self.assertEqual(samples["train"][1].shape, (2, 2, 4))

    def test_feature_scaling_is_fitted_on_training_rows_only(self):
        frame = pd.DataFrame(
            {
                "feature": [1.0, 3.0, 100.0],
                "split": ["train", "train", "test"],
            }
        )

        _, preprocessing = forecast_module.scale_features(
            frame, ["feature"], frame["split"].eq("train")
        )

        self.assertEqual(preprocessing["scaler_mean"], [2.0])

    def test_forecaster_checkpoint_loads_with_weights_only(self):
        model = forecast_module.SequenceForecaster(
            input_size=2,
            hidden_size=4,
            output_size=1,
            architecture="gru",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            forecast_module.save_checkpoint(
                path,
                model,
                "gru",
                "test",
                {"feature_columns": ["a", "b"]},
            )
            checkpoint = forecast_module.torch.load(
                path, map_location="cpu", weights_only=True
            )

        self.assertEqual(checkpoint["architecture"], "gru")
        self.assertIn("state_dict", checkpoint)


if __name__ == "__main__":
    unittest.main()
