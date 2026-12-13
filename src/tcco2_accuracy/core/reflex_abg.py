"""Per-draw outcomes of a reflex arterial blood gas (ABG) policy on usable rounded displays."""

import numpy as np

from .referral_policy import DISPLAY, NO_NEGATIVE, NO_POSITIVE


def evaluate_band_policy(joint, cuts, *, all_abg=False):
    """Partition joint arterial-class and display masses into six outcomes per draw.

    The final axes are arterial class (<45, ≥45 mmHg) and the 83 ordered display
    bins (<20, 20, ..., 100, >100 mmHg). The cuts give the last negative and
    first positive displays. Their open interval contains the inclusive referral
    band. Both tails receive direct calls under every selective policy.
    """
    joint = np.asarray(joint)
    if joint.shape[-2:] != (2, len(DISPLAY) + 2):
        raise ValueError("Expected two arterial classes and 83 rounded-display bins")
    last_negative, first_positive = cuts
    if not NO_NEGATIVE <= last_negative < first_positive <= NO_POSITIVE:
        raise ValueError("Expected ordered call cutoffs around the referral band")
    if all_abg:
        if (last_negative, first_positive) != (NO_NEGATIVE, NO_POSITIVE):
            raise ValueError("ABG for all covers every display")
        start, stop = 0, joint.shape[-1]
    else:
        # Bin 0 is every display <20 and bin 82 is every display >100.
        start = last_negative - NO_NEGATIVE + 1
        stop = first_positive - NO_NEGATIVE

    low = joint[..., :start].sum(axis=-1)
    referred = joint[..., start:stop].sum(axis=-1)
    high = joint[..., stop:].sum(axis=-1)
    negative, positive = low.sum(axis=-1), high.sum(axis=-1)
    return {
        "TN": low[..., 0],
        "FN": low[..., 1],
        "TP": high[..., 1],
        "FP": high[..., 0],
        "ABG_positive": referred[..., 1],
        "ABG_negative": referred[..., 0],
        "negative": negative,
        "positive": positive,
        "referral": np.ones_like(negative) if all_abg else referred.sum(axis=-1),
        "efficiency": negative + positive,
    }
