import tempfile
import unittest
from types import SimpleNamespace

import pandas as pd

from gears.pertdata import PertData
from scripts.train_pertfuse import check_reference, split_manifest


class ManifestTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        data = self.data = PertData.__new__(PertData)
        data.dataset_name = "fixture"
        data.dataset_path = temp.name
        data.adata = SimpleNamespace(
            obs=pd.DataFrame({"condition": ["ctrl"] + [f"G{i}+ctrl" for i in range(40)]}),
            var=pd.DataFrame({"gene_name": ["X", "Y"]}),
        )

    def test_fresh_and_cached_splits_use_eighty_percent(self):
        self.data.prepare_split(seed=1)
        fresh = split_manifest(self.data)
        self.assertEqual(fresh["train_gene_set_size"], 0.8)
        self.assertEqual(len(fresh["conditions"]["test"]), 8)
        self.data.prepare_split(seed=1)
        check_reference(split_manifest(self.data), fresh)

    def test_old_cache_cannot_replace_the_benchmark_split(self):
        self.data.prepare_split(seed=1, train_gene_set_size=0.75)
        old = split_manifest(self.data)
        self.data.prepare_split(seed=1)
        current = split_manifest(self.data)
        self.assertEqual(len(current["conditions"]["test"]), 8)
        with self.assertRaisesRegex(ValueError, "conditions"):
            check_reference(current, old)

    def test_mismatched_cells_genes_and_leakage(self):
        self.data.prepare_split(seed=1)
        ref = split_manifest(self.data)
        self.data.adata.obs = self.data.adata.obs.iloc[::-1]
        check_reference(split_manifest(self.data), ref)
        self.data.adata.var = self.data.adata.var.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "gene_order"):
            check_reference(split_manifest(self.data), ref)
        self.data.adata.obs.index = self.data.adata.obs.index + 1
        with self.assertRaisesRegex(ValueError, "cells"):
            check_reference(split_manifest(self.data), ref)
        self.data.set2conditions['test'].append("ctrl")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            split_manifest(self.data)

    def test_rejects_mislabeled_cache_with_valid_coverage(self):
        self.data.prepare_split(seed=1, train_gene_set_size=0.75)
        self.data.train_gene_set_size = 0.8
        with self.assertRaisesRegex(ValueError, "membership disagrees"):
            split_manifest(self.data)
