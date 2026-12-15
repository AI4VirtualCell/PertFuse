"""Exercise the standalone test-condition audit without model dependencies."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_benchmark_split.py"


class BenchmarkSplitTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = {
            "dataset": "norman_hvg5000",
            "seed": 2,
            "train_gene_set_size": 0.8,
            "conditions": {"train": ["ctrl"], "val": ["D+ctrl"], "test": ["ctrl+A", "C+B"]},
        }
        self.rows = (
            "DataSet,method,perturb,DEG,metric,seed\n"
            "Norman,GEARS,A,100,mse,2\n"
            "Norman,GEARS,B+C,100,mse,2\n"
            "Norman,scGPT,B+C,100,mse,2\n"
            "Norman,scGPT,A,100,mse,2\n"
            "Norman,GEARS,X,100,mse,1\n"
            "Adamson,GEARS,X,100,mse,2\n"
            "Norman,GEARS,X,20,mse,2\n"
            "Norman,GEARS,X,100,edistance,2\n"
        )

    def audit(self):
        manifest = self.root / "split_manifest.json"
        manifest.write_text(json.dumps(self.manifest))
        source = self.root / "scores.csv"
        source.write_text(self.rows)
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--manifest", str(manifest),
             "--csv", str(source), "--dataset", "Norman"],
            capture_output=True, text=True,
        )

    def test_normalizes_conditions_and_selects_manifest_seed(self):
        result = self.audit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 test conditions match 2 methods", result.stdout)

    def test_same_counts_different_members(self):
        self.manifest["conditions"]["test"] = ["A+ctrl", "B+X"]
        result = self.audit()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing from PertFuse ['B+C']", result.stderr)
        self.assertIn("extra in PertFuse ['B+X']", result.stderr)

    def test_other_method_disagrees_with_gears(self):
        self.rows = self.rows.replace("scGPT,A", "scGPT,X")
        result = self.audit()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("scGPT:", result.stderr)

    def test_requires_reference_and_compatible_fraction(self):
        self.manifest["train_gene_set_size"] = 0.75
        result = self.audit()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("train_gene_set_size=0.8", result.stderr)
        self.manifest["train_gene_set_size"] = 0.8
        self.rows = self.rows.replace("GEARS", "other")
        result = self.audit()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No GEARS", result.stderr)


if __name__ == "__main__":
    unittest.main()
