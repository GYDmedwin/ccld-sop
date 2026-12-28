"""Checks for the upstream-controller treatment in the role comparison."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from experiments.role import upstream


class NativeControllerTest(unittest.TestCase):
    def test_located_exit_uses_owned_spare(self):
        result = upstream.decide(["v0001"], "v0001", rank=3, spare="v0002", job_id=23, exit_code=-9)
        self.assertEqual(result["events"][1], {
            "type": "exit", "data": {"type": "root_cause", "rank": 3, "host": "v0001", "exit_code": -9}})
        self.assertEqual([row["signal"] for row in result["trace"]],
                         ["START_SUCCESS", "LOG_RUNNING", "LOG_EXIT", "STOP_SUCCESS",
                          "START_SUCCESS", "LOG_RUNNING"])
        self.assertEqual(result["trace"][2]["next_command"], "STOP_TRAINING")
        self.assertEqual(result["trace"][3]["next_command"], "START_TRAINING")
        self.assertEqual(result["launches"], [["v0001"], ["v0002"]])
        self.assertEqual(result["excluded"], ["v0001"])
        self.assertEqual(result["action"], "REPLACE")
        self.assertEqual([p["passed"] for p in result["simulated_probes"]], result["launches"])
        self.assertEqual(result["job_id"], "23")
        self.assertFalse(result["real_drain"] or result["real_training"])

    def test_exit_encoding_sensitivity(self):
        for event in ("root_cause", "global_rank", "node"):
            for spare, expected in ((None, "RESTART"), ("v0002", "REPLACE")):
                with self.subTest(event=event, spare=spare):
                    r = upstream.decide(["v0001"], "v0001", event=event, rank=3,
                                        spare=spare, exit_code=-9)
                    self.assertEqual(r["action"], expected)
                    self.assertEqual(r["hosts"], [spare or "v0001"])

    def test_no_spare_uses_native_recheck(self):
        result = upstream.decide(["v0001"], "v0001", rank=3)
        self.assertEqual(result["action"], "RESTART")
        self.assertEqual(result["launches"], [["v0001"], ["v0001"]])
        self.assertEqual(result["retry_delays_s"], [60])
        self.assertEqual(result["simulated_probes"][1]["file"], "abnormal_nodes.txt")
        self.assertEqual(result["excluded"], [])
        for health in ("fail", "unknown"):
            with self.subTest(health=health):
                r = upstream.decide(["v0001"], "v0001", rank=3, health=health)
                self.assertTrue(r["retry_limit_reached"])
                self.assertEqual(r["action"], "WAIT")
                self.assertEqual(r["hosts"], [])
                self.assertEqual(r["excluded"], ["v0001"])
                self.assertEqual(r["simulated_probes"][-1]["ok"], health == "fail")

    def test_rank_only_in_root_cause_needs_review(self):
        result = upstream.decide(["v0001"], None, rank=3, spare="v0002")
        self.assertEqual(result["action"], "REVIEW")
        self.assertEqual(result["hosts"], [])
        self.assertEqual(result["launch_stops"], 0)
        self.assertEqual(result["trace"][-1]["next_command"], "NONE")
        self.assertIn("root_cause has no host", result["trace"][-1]["extra"][0])
        # An explicit global_rank event has a different native handler branch.
        mapped = upstream.decide(["v0001", "v0002"], None, rank=11, spare="v0003", event="global_rank")
        self.assertEqual(mapped["excluded"], ["v0002"])
        self.assertEqual(mapped["hosts"], ["v0001", "v0003"])

    def test_no_cross_case_blacklist(self):
        for event, action, stops in (("node", "REPLACE", 1), ("normal", "CONTINUE", 0),
                                     ("hang", "RESTART", 1)):
            r = upstream.decide(["v0001"], "v0001", event=event, spare="v0002")
            self.assertEqual((r["action"], r["launch_stops"]), (action, stops))
            self.assertEqual(r["launches"][0], ["v0001"])

    def test_invalid_mapping_rejected(self):
        with self.assertRaises(ValueError):
            upstream.decide(["v0001", "v0002"], "v0001", rank=8)
        with self.assertRaises(ValueError):
            upstream.decide(["v0001"], "v0001", spare="v0001")

    def test_staged_driver_is_self_contained_and_checks_source(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "kit"
            upstream.stage(folder)
            self.assertTrue((folder / "cm_live/upstream/LICENSE").is_file())
            command = [sys.executable, "-B", "-S", "-c",
                       "import upstream as u, json; print(json.dumps(u.decide("
                       "['v0001'], 'v0001', rank=3, spare='v0002')))"]
            result = json.loads(subprocess.check_output(command, cwd=folder))
            self.assertEqual(result["hosts"], ["v0002"])
            self.assertEqual(result["upstream_commit"], upstream.COMMIT)
            self.assertFalse(list(folder.rglob("*.pyc")))
            # Alter only the throwaway kit, and fail before importing the copy.
            (folder / "cm_live/cm_live.py").write_text("raise AssertionError()")
            proc = subprocess.run(command, cwd=folder, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("CM checksum mismatch", proc.stderr)
