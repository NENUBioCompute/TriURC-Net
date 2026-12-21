import tempfile
import unittest
from pathlib import Path

import numpy as np

from main_experiment.synthetic import generate
from triurc.data.cohort import Cohort


class SyntheticTests(unittest.TestCase):
    def test_repeatable_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = generate(tmp)
            original = path.read_bytes()
            self.assertEqual(generate(tmp).read_bytes(), original)
            cohort = Cohort.load(Path(tmp))
            with np.load(path, allow_pickle=False) as z:
                self.assertIn("synthetic_seed", z.files)
        self.assertEqual(len(np.unique(cohort.subject)), 100)
        self.assertEqual(len(cohort.subject), 125)
        self.assertEqual(cohort.diagnosis.dtype, np.int64)
        for values in (cohort.image, cohort.fine):
            self.assertFalse(values[~cohort.available].any())
        m, p = cohort.available.T
        partial = np.isnan(cohort.clinical).any(1)
        for _, _, test in cohort.splits.values():
            for mask in (m & ~p, p & ~m, m & p & ~partial, m & p & partial):
                self.assertEqual(set(cohort.diagnosis[test[mask[test]]]), set(range(5)))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cohort.npz"
            path.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                generate(tmp)
            self.assertEqual(path.read_bytes(), b"unrelated")
