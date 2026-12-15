import unittest

from gears.gi import classify_gi, precision_at_k


LOW = dict(mag=0.5, eq_contr=0.1, dcor=0.2, corr_fit=-0.3)
HIGH = dict(mag=1.2, eq_contr=0.9, dcor=0.9, corr_fit=0.95)
EDGE = dict(mag=1.15, eq_contr=0.28, dcor=0.85, corr_fit=0.88)


class GeneticInteractionTest(unittest.TestCase):
    def test_strict_cutoffs_and_overlapping_labels(self):
        for protocol in ("gears", "manuscript"):
            for mag in (1.0, 1.15):
                self.assertFalse(any(classify_gi(dict(EDGE, mag=mag), protocol=protocol).values()))
        self.assertEqual(classify_gi(dict(LOW, ts=object(), dominance=float("nan"))),
                         dict(synergy=False, epistasis=True, redundancy=False,
                              suppression=True, neomorphism=True))
        self.assertTrue(classify_gi(HIGH, protocol="manuscript")["epistasis"])
        self.assertFalse(classify_gi(LOW, protocol="manuscript")["epistasis"])

    def test_rank_by_prediction_match_by_id_and_threshold_observations(self):
        predicted = {"A": LOW, "B": EDGE, "C": HIGH}
        observed = {"C": HIGH, "B": EDGE, "A": LOW}
        for protocol in ("gears", "manuscript"):
            self.assertEqual(list(precision_at_k(predicted, observed, 1, protocol=protocol).values()),
                             [1.0] * 5)
            self.assertEqual(list(precision_at_k(predicted, observed, 2, protocol=protocol).values()),
                             [0.5] * 5)
        observed["C"] = LOW
        self.assertEqual(precision_at_k(predicted, observed, 1)["epistasis"], 1.0)
        self.assertEqual(precision_at_k(predicted, observed, 1, protocol="manuscript")["epistasis"], 0.0)

    def test_rank_all_pairs_even_if_predictions_do_not_cross_thresholds(self):
        pred = {"A": EDGE, "B": dict(EDGE, mag=1.05)}
        self.assertEqual(precision_at_k(pred, {"A": HIGH, "B": LOW}, 1)["synergy"], 1.0)

    def test_reject_invalid_inputs(self):
        for bad in ({}, dict(LOW, dcor=1.1), dict(LOW, eq_contr=float("nan")),
                    dict(LOW, mag=float("inf")), dict(LOW, corr_fit=-2)):
            with self.assertRaises(ValueError):
                classify_gi(bad)
            with self.assertRaises(ValueError):
                precision_at_k({"a": LOW}, {"a": bad}, 1)
        with self.assertRaises(ValueError):
            classify_gi(LOW, protocol="unknown")
        with self.assertRaises(ValueError):
            precision_at_k({"a": LOW}, {"b": LOW}, 1)
        for k in (0, True, 1.5, 2):
            with self.assertRaises(ValueError):
                precision_at_k({"a": LOW}, {"a": LOW}, k)

    def test_gi_predict_uses_pertfuse_mean_keys_and_control(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import numpy as np
        from gears.scgears import scGEARS

        model = scGEARS.__new__(scGEARS)
        model.config = {'uncertainty': False}
        model.adata = object()
        base = np.array([10., 20., 30.])
        model.predict = Mock(return_value={'A_ctrl': base + 1, 'B_ctrl': base + 2,
                                           'A_B': base + 3, 'all_A_B': [base]})
        with patch('gears.scgears.get_mean_control', return_value=SimpleNamespace(values=base)), \
                patch('gears.scgears.get_GI_params', return_value=dict(LOW)) as scores:
            result = model.GI_predict(['A', 'B'], None, protocol='gears')
            self.assertTrue(result['subtypes']['epistasis'])
            profiles, combo = scores.call_args.args
            self.assertEqual(combo, ['A', 'B'])
            self.assertEqual(set(profiles), {'A+ctrl', 'B+ctrl', 'A+B'})
            np.testing.assert_allclose(profiles['A+B'], [3., 3., 3.])
