"""The four-bin case detects weight swaps, rescoring a fixed band, and omitting tail ABGs."""

import numpy as np
import pytest

from tcco2_accuracy.core.referral_frontier import band_at_budget, expected_bands, referral_frontier


def test_opposite_weights_reselect_the_single_referred_display():
    mass = np.zeros((2, 83))
    risk = np.array([0.01, 0.35, 0.65, 0.99])
    mass[:, 24:28] = 0.24 * np.vstack((1 - risk, risk))  # TcCO₂ 43 through 46
    mass[:, [0, -1]] = 0.01
    bands = expected_bands(mass)
    assert len(bands) == 3403
    assert min(b.referral for b in bands.values()) == pytest.approx(0.04)

    for weights, selected in (((3, 1), (43, 45)), ((1, 3), (44, 46))):
        curve = referral_frontier(bands.values(), weights)
        band = band_at_budget(curve, 0.28)
        assert band.cuts == selected
        assert band.referral == pytest.approx(0.28)
        assert band.weighted_errors(weights) == pytest.approx(0.0936)
        with pytest.raises(ValueError, match="No feasible"):
            band_at_budget(curve, 0.03)
