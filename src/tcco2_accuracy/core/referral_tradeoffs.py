"""Independent display-risk boundaries and paired, one-sided policy changes."""

import numpy as np

from .referral_policy import DISPLAY, display_policy, evaluate_policy


def independent_display_policy(lower, upper, *, negative_cap, positive_cap):
    """Freeze two certified boundaries; caps are probabilities, not FNR/FPR."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (
        lower.shape != DISPLAY.shape
        or upper.shape != DISPLAY.shape
        or not np.isfinite([lower, upper]).all()
        or np.any(lower < 0)
        or np.any(upper > 1)
        or np.any(lower > upper)
    ):
        raise ValueError("Expected ordered finite probability bounds at all 81 displays")
    # Compose the existing qualified prefix/suffix without changing the integral
    # implementation whose whole-file digest authenticates the saved cache.
    negative = display_policy(lower, upper, negative_cap)[0]
    positive = display_policy(lower, upper, positive_cap)[1]
    return negative, positive


def paired_tradeoff(joint, strict, loose, *, direction):
    """Return extra referrals and avoided errors on the same posterior draws.

    Sum only displays reclassified from a definitive call to ABG. This avoids
    subtracting almost equal whole-population totals, including for zero mass.
    """
    evaluate_policy(joint, strict)
    evaluate_policy(joint, loose)
    if direction == "negative":
        if strict[1] != loose[1] or strict[0] > loose[0]:
            raise ValueError("Tighten only the negative boundary")
        changed = (DISPLAY > strict[0]) & (DISPLAY <= loose[0])
        error_class = 1
    elif direction == "positive":
        if strict[0] != loose[0] or strict[1] < loose[1]:
            raise ValueError("Tighten only the positive boundary")
        changed = (DISPLAY >= loose[1]) & (DISPLAY < strict[1])
        error_class = 0
    else:
        raise ValueError("Direction must be negative or positive")
    mass = np.asarray(joint)[..., 1:-1][..., changed]
    extra = mass.sum(axis=(-1, -2))
    avoided = mass[..., error_class, :].sum(axis=-1)
    if not np.isfinite(extra).all() or not np.isfinite(avoided).all():
        raise ValueError("Nonfinite changed-bin masses")
    if np.any(avoided < 0) or np.any(extra < avoided):
        raise ArithmeticError("Avoided errors must be a subset of additional referrals")
    return extra, avoided
