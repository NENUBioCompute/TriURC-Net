"""Data-free checks for the joint experiment and its provenance."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "main_experiment"))
from aggregate import load, validate_joint, TASKS, MODES
sys.path.pop(0)


class JointExperiment(unittest.TestCase):
    def setUp(self):
        self.audit = dict(strategy="joint_cndh", tasks=TASKS,
                          weights={str(i): hashlib.sha256(bytes([i])).hexdigest() for i in range(1, 6)},
                          sharing={str(i): dict(task_mix=np.eye(4).tolist()) for i in range(1, 6)})
        self.rows = pd.DataFrame(
            [(i, t, m, i, 0.1) for i in range(1, 6) for t in TASKS for m in MODES],
            columns=["fold", "task", "mode", "row", "cutoff"])

    def test_report_bound_to_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "predictions.csv.gz"
            self.rows.to_csv(path, index=False)
            self.audit["prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "audit.json").write_text(json.dumps(self.audit))
            pd.testing.assert_frame_equal(load(root)[1], self.rows)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                load(root)

    def test_require_joint_checkpoints(self):
        for change in [dict(strategy="unknown"), dict(weights={}), dict(tasks=TASKS[::-1])]:
            with self.assertRaises(ValueError):
                validate_joint(self.audit | change, self.rows)
        self.audit["sharing"]["3"]["task_mix"] = [[1]]
        with self.assertRaisesRegex(ValueError, "mixing"):
            validate_joint(self.audit, self.rows)

    def test_same_model_conditions(self):
        with self.assertRaisesRegex(ValueError, "combinations"):
            validate_joint(self.audit, self.rows.iloc[1:])
        self.rows.loc[0, "cutoff"] = 0.8
        with self.assertRaisesRegex(ValueError, "cutoff"):
            validate_joint(self.audit, self.rows)
