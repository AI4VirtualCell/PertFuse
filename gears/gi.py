"""Genetic interaction labels and retrieval from scutils.get_coeffs scores.

GEARS reference (get_prec_atk):
https://github.com/yhr91/gears_misc/blob/f88211870dfa89c38a2eedbd69ca1abd28a25f3c/paper/fig_utils.py#L727-L757
"""

from collections.abc import Mapping
from math import inf, isfinite
from numbers import Integral, Real
from operator import gt, lt


def _rules(protocol):
    if protocol not in ("gears", "manuscript"):
        raise ValueError("protocol must be 'gears' or 'manuscript'")
    return {
        "synergy": ("mag", gt, 1.15),
        "epistasis": ("eq_contr", lt if protocol == "gears" else gt, 0.28),
        "redundancy": ("dcor", gt, 0.85),
        "suppression": ("mag", lt, 1.00),
        "neomorphism": ("corr_fit", lt, 0.88),
    }


def _validate(scores):
    if not isinstance(scores, Mapping):
        raise ValueError("Expected a get_coeffs score mapping")
    for field, low, high in (("mag", 0, inf), ("eq_contr", 0, 1),
                             ("dcor", 0, 1), ("corr_fit", -1, 1)):
        x = scores.get(field)
        if (not isinstance(x, Real) or isinstance(x, bool)
                or not isfinite(x) or not low <= x <= high):
            raise ValueError(f"Missing or invalid {field}: {x!r}")


def classify_gi(scores, *, protocol="gears"):
    """Return five independent flags. GEARS uses eq_contr < 0.28 for
    epistasis. Select 'manuscript' for the Fig. 4b subset (eq_contr > 0.28).
    """
    _validate(scores)
    return {name: bool(compare(scores[field], cutoff))
            for name, (field, compare, cutoff) in _rules(protocol).items()}


def precision_at_k(predicted, observed, k=10, *, protocol="gears"):
    """Score matching {pair_id: scores} mappings against observed cutoffs.

    Rank all predictions toward the positive tail, retaining input order
    for ties. The optional 'manuscript' mode ranks high eq_contr first to
    match the Fig. 4b criterion. GEARS ranks low eq_contr first.
    """
    if not isinstance(predicted, Mapping) or not isinstance(observed, Mapping):
        raise ValueError("Expected score mappings keyed by pair ID")
    if predicted.keys() != observed.keys():
        raise ValueError("Predicted and observed pair IDs must match")
    if not isinstance(k, Integral) or isinstance(k, bool) or not 1 <= k <= len(predicted):
        raise ValueError("k must be a positive integer no larger than the pair count")
    rules = _rules(protocol)
    for pair in predicted:
        _validate(predicted[pair])
        _validate(observed[pair])
    result = {}
    for name, (field, compare, cutoff) in rules.items():
        ranked = sorted(predicted, key=lambda p: predicted[p][field], reverse=compare is gt)
        hits = sum(bool(compare(observed[p][field], cutoff)) for p in ranked[:k])
        result[name] = hits / k
    return result
