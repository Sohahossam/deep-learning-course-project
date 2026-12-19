import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_forecasters as forecaster


def fixture():
    f=pd.DataFrame({"timestamp_utc":pd.date_range("2020-01-01",periods=30,freq="h",tz="UTC"),
                    "split":["train"]*10+["validation"]*10+["test"]*10,
                    "visibility_m":[3000+10*i for i in range(30)]})
    for h in (1,3,6):
        f[f"visibility_{h}h_m"]=f["visibility_m"].shift(-h).where(f["split"].eq(f["split"].shift(-h)))
    return f


class SequenceTests(unittest.TestCase):
    def test_labels_match_observations(self):
        forecaster.validate_visibility_targets(fixture())

    def test_target_cannot_reach_next_split(self):
        f=fixture()
        f.loc[9,"visibility_1h_m"]=f.loc[10,"visibility_m"]
        with self.assertRaisesRegex(ValueError,"same split"):
            forecaster.validate_visibility_targets(f)

    def test_seed_reaches_training_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); f=d/"visibility.csv"; dest=d/"run.json"
            fixture().to_csv(f,index=False)
            with patch.object(forecaster,"fit_visibility_forecasters",return_value={}) as fit:
                with patch.object(sys,"argv",["train","--tasks","visibility","--seed","73","--threads","1",
                                             "--visibility",str(f),"--output",str(dest)]):
                    forecaster.main()
                self.assertEqual(fit.call_args.kwargs["seed"],73)
                self.assertEqual(json.loads(dest.read_text())["method"]["seed"],73)

if __name__=="__main__":
    unittest.main()
