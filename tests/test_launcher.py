"""Exercise the Linux launcher without any ADNI records or GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data, self.output = self.root / "data", self.root / "experiment"
        self.data.mkdir()

    def launch(self, action, *args):
        argv = ["run.py", action, "--device", "cpu", "--data", str(self.data),
                "--output", str(self.output), *args]
        with patch.object(sys, "argv", argv), patch.object(run, "run") as process, \
                patch.object(run, "check_inputs") as check:
            run.main()
            return check, [c.args for c in process.call_args_list]

    def test_train_uses_own_encoders_and_models(self):
        work = self.output / "run"
        for i in range(1, 6):
            folder = work / f"fold_{i}"
            folder.mkdir(parents=True)
            (folder / "model.json").write_text(json.dumps(dict(quick=False)))
        (self.output / "experiment.json").write_text(json.dumps(
            dict(action="train", device="cpu", weights=None)))
        check, commands = self.launch("train")
        check.assert_called_once_with(self.data, False)
        self.assertEqual([cmd[2] for cmd in commands[:2]], ["pretrain", "train"])
        for cmd in commands[:2]:
            self.assertNotIn("--quick", cmd)
            self.assertNotIn("--folds", cmd)
        for cmd in commands[1:3]:
            self.assertEqual(cmd[cmd.index("--weights") + 1], work)
        self.assertEqual(commands[2][0], "main_experiment/infer.py")
        self.assertEqual(commands[-1][0], "main_experiment/verify.py")

    def test_replay_preserves_reference_check(self):
        check, commands = self.launch("replay")
        check.assert_called_once_with(self.data, True)
        self.assertNotIn("--weights", commands[0])
        self.assertEqual(commands[1][-2:], ("--bootstrap", "2000"))
        self.assertEqual(self.launch("report")[1], commands[1:])
        self.assertEqual(self.launch("verify")[1], commands[-1:])

    def test_report_exports_individual_figures_and_workbook_then_verifies(self):
        check, commands = self.launch("report")
        check.assert_not_called()
        self.assertEqual([cmd[0] for cmd in commands], [
            "main_experiment/aggregate.py",
            "main_experiment/figures.py",
            "main_experiment/refresh.py",
            "main_experiment/verify.py",
        ])

    def test_demo_is_isolated_and_runs_all_folds(self):
        for full in (False, True):
            self.output = self.root / ("full" if full else "short")
            args = ["run.py", "demo", "--device", "cpu", "--output", str(self.output)]
            if full:
                args.append("--full")

            def stage(*cmd, **kwargs):
                if cmd[:3] == ("-m", "triurc", "train"):
                    for i in range(1, 6):
                        folder = self.output / "run" / f"fold_{i}"
                        folder.mkdir(parents=True)
                        (folder / "model.json").write_text(json.dumps({"quick": not full}))

            with patch.object(sys, "argv", args), patch.dict("os.environ", {"DATA_DIR": str(self.data)}), \
                    patch.object(run, "run", side_effect=stage) as calls, \
                    patch.object(run, "check_inputs") as check:
                run.main()
            check.assert_not_called()
            self.assertFalse(any(self.data.iterdir()))
            commands = [c.args for c in calls.call_args_list]
            for cmd in commands[:3]:
                self.assertEqual(cmd[cmd.index("--data") + 1], self.output / "synthetic")
                self.assertNotIn("--folds", cmd)
            for cmd in commands[:2]:
                self.assertEqual("--quick" in cmd, not full)
            self.assertEqual(commands[2][0], "main_experiment/infer.py")
            self.assertEqual(commands[-1][0], "main_experiment/verify.py")

    def test_replay_requires_more_than_cohort(self):
        (self.data / "cohort.npz").touch()
        with self.assertRaisesRegex(SystemExit, "reference.csv"):
            run.check_inputs(self.data, True)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            run.check_inputs(self.data, False)
