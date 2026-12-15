"""Numerical checks of the signed condition-level PCC-delta in Note S3."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gears.inference import compute_metrics, pearson_delta, ranked_de_indices


class PearsonDeltaTest(unittest.TestCase):
    def test_control_subtraction_and_signed_macro_average(self):
        ctrl = np.array([10., 20., 30., 40.])
        change = np.array([1., 2., -1., -2.])
        # Unequal cell counts. A's per-cell predictions differ, with a mean
        # exactly opposite to truth, despite high raw expression correlation.
        noise = np.array([0., 3., 1., -1.])
        pred = ctrl + np.array([-change + noise, -change - noise, change,
                                np.zeros(4), np.zeros(4)])
        truth = ctrl + np.array([change, change, change, change, np.zeros(4)])
        results = dict(pert_cat=np.array(['A', 'A', 'B', 'C', 'ctrl']),
                       pred=pred, truth=truth, pred_de=pred, truth_de=truth)
        scores, per_pert = compute_metrics(results, ctrl)
        self.assertGreater(per_pert['A']['pearson'], 0.9)
        self.assertAlmostEqual(per_pert['A']['pearson_delta'], -1.)
        self.assertAlmostEqual(per_pert['B']['pearson_delta'], 1.)
        self.assertTrue(np.isnan(per_pert['C']['pearson_delta']))
        self.assertNotIn('pearson_delta', per_pert['ctrl'])
        self.assertAlmostEqual(scores['pearson_delta'], 0.)
        self.assertEqual(scores['n_conditions'], 3)
        self.assertEqual(scores['pearson_delta_n_defined'], 2)
        raw, _ = compute_metrics(results)
        self.assertEqual(set(raw), {'pearson', 'pearson_de', 'mse', 'mse_de'})
        for name in raw:
            self.assertEqual(raw[name], scores[name])

    def test_ranked_panels_use_gene_ids_and_matching_control_columns(self):
        names = pd.Index([f'g{i}' for i in range(120)])
        adata = SimpleNamespace(
            var_names=names,
            obs=pd.DataFrame({'condition': ['A', 'ctrl', 'B'],
                              'condition_name': ['cell_A', 'cell_ctrl', 'cell_B']}),
            uns={'rank_genes_groups_cov_all': {'cell_A': names[::-1], 'cell_B': names}},
        )
        ranks = ranked_de_indices(adata)
        ctrl = np.arange(120, dtype=float) + 10
        actual = np.tile([-1., 1.], 60)
        predicted = actual.copy()
        predicted[-20:] *= -1
        pred = np.tile(ctrl + predicted, (2, 1))
        truth = np.tile(ctrl + actual, (2, 1))
        results = dict(pert_cat=np.array(['A', 'B']), pred=pred, truth=truth,
                       pred_de=pred[:, :20], truth_de=truth[:, :20])
        scores, by_condition = compute_metrics(results, ctrl, ranks)
        self.assertAlmostEqual(by_condition['A']['pearson_delta_de'], -1.)
        self.assertAlmostEqual(by_condition['B']['pearson_delta_de'], 1.)
        self.assertAlmostEqual(by_condition['A']['pearson_delta_top100_de'], 0.6)
        self.assertAlmostEqual(scores['pearson_delta_top100_de'], 0.8)
        self.assertAlmostEqual(scores['pearson_delta'], 2 / 3)

    def test_undefined_scores_and_insufficient_panels(self):
        ctrl = np.arange(20, dtype=float)
        pred = ctrl + 3.
        truth = ctrl * 2.
        results = dict(pert_cat=np.array(['A']), pred=pred[None], truth=truth[None],
                       pred_de=pred[None], truth_de=truth[None])
        metrics, _ = compute_metrics(results, ctrl, {'A': np.arange(20)})
        for key in ('pearson_delta', 'pearson_delta_de', 'pearson_delta_top100_de'):
            self.assertTrue(np.isnan(metrics[key]))
            self.assertEqual(metrics[key + '_n_defined'], 0)
        self.assertTrue(np.isnan(pearson_delta(truth, pred, ctrl)))
        self.assertTrue(np.isnan(pearson_delta(truth, truth, ctrl, [0])))
        with self.assertRaises(ValueError):
            pearson_delta(pred, truth, ctrl, [2, -1])
        with self.assertRaises(ValueError):
            pearson_delta(pred, truth, ctrl[:-1])
