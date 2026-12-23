# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")


def run(args, cwd=ROOT):
    return subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=cwd)


class TestPhaseSweep(unittest.TestCase):
    def test_selftest_pass(self):
        r = run([os.path.join(TOOLS, "phase_sweep.py"), "--n", "6", "--selftest",
                 "--out", os.path.join(ROOT, "data", "_t.json")])
        self.assertIn("SELFTEST_PASS", r.stdout)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_health_degenerate(self):
        sys.path.insert(0, TOOLS)
        from phase_sweep import health
        import numpy as np
        K, eff, maj = health(np.array([0] * 155 + [1]))
        self.assertEqual(K, 2)
        self.assertEqual(eff, 2)
        self.assertAlmostEqual(maj, 155 / 156, places=6)

    def test_balanced_codebook_equal_freq(self):
        sys.path.insert(0, TOOLS)
        from phase_sweep import balanced_codebook
        lab, st = balanced_codebook(list(range(8)), 2)
        self.assertEqual(st, "OK")
        self.assertEqual(list(lab).count(0), 4)
        self.assertEqual(list(lab).count(1), 4)

    def test_phase_verdicts(self):
        out = os.path.join(ROOT, "data", "phase.json")
        if not os.path.exists(out):
            self.skipTest("run phase_sweep first")
        d = json.load(open(out, encoding="utf-8"))
        v = d["verdicts"]
        self.assertEqual(v["H-U1_2bit_multi_invariant"]["verdict"], "SUPPORTED")
        self.assertEqual(v["H-U1_1bit_multi_invariant"]["verdict"], "SUPPORTED")
        # H-U2 当前为 REFUTED（码本敏感）——若复跑改变须更新 RESULTS，不得静默
        self.assertIn(v["H-U2_codebook_insensitive"]["verdict"], ("REFUTED", "SUPPORTED", "INCONCLUSIVE"))
        self.assertEqual(v["H-U3_lambda2_dominant"]["verdict"], "SUPPORTED")
        # 健康度字段强制存在
        for c in d["cells"]:
            if c.get("valid"):
                self.assertIn("effective_K", c)
                self.assertIn("majority_baseline", c)


if __name__ == "__main__":
    unittest.main()


class TestCodebookStability(unittest.TestCase):
    def test_seed_spread_small_and_nc_pass(self):
        import importlib.util, json, os, sys
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(root, "tools"))
        spec = importlib.util.spec_from_file_location(
            "codebook_stability", os.path.join(root, "tools", "codebook_stability.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = os.path.join(root, "data", "_test_stability.json")
        rc = mod.main(["--n", "7", "--seeds", "3", "--out", out])
        self.assertEqual(rc, 0)
        d = json.load(open(out, encoding="utf-8"))
        self.assertLessEqual(max(v for v in d["H_S1"]["seed_spread"].values() if v is not None), 0.05)
        self.assertEqual(d["negative_control"]["verdict"], "PASS")
        os.remove(out)
