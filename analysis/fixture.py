"""Deterministic four-chain input for the public smoke run, with analytic test targets."""

import numpy as np
from inverse_figure import CUTS, ExactReadingLaw, summarize
from referral_inputs import GROUPS

from analysis.inputs import prediction_row
from tcco2_accuracy.core.conditional_reporting import threshold_probability
from tcco2_accuracy.core.future_setting import PredictiveKernel, inverse_summary
from tcco2_accuracy.core.referral_policy import class_joint, risk_bounds


def setting(group):
    a = np.array([32, 45, 52, 68])
    w = np.array([0.45, 0.30, 0.20, 0.05])
    i = list(GROUPS).index(group)
    theta = np.zeros((4, 32, 5))
    theta[..., 0] = np.tile([-1.0, 1.0], 16) + i / 4
    theta[..., 1] = np.log((5.0 + i / 2) ** 2)
    kernels = [PredictiveKernel(theta, order=n) for n in (32, 64)]
    law = ExactReadingLaw(a, w)
    fine_classes = law.joint(theta, 64)
    bands = summarize(fine_classes, law.joint(theta, 32))
    densities = fine_classes.mean(axis=(0, 1))
    grid = []
    for j, t in enumerate(law.readings):
        prediction = inverse_summary(kernels[1], a, w, t)
        p, bounds = [], []
        for k, cutoff in enumerate(CUTS, start=1):
            below, above = densities[j, :k].sum(), densities[j, k:].sum()
            total = below + above
            # Compute the smaller tail directly before rounding the near-one probability.
            estimate = 1 - below / total if below < above else above / total
            value, bracket = threshold_probability(estimate, a[w > 0] >= cutoff)
            p.append(value)
            bounds.append(bracket)
        q = prediction["quantiles"]
        np.testing.assert_allclose(p[0], prediction["probability_ge"], atol=1e-13)
        # The fixture has two equiprobable Gaussian laws and no quadrature heterogeneity.
        report = dict(quantiles=[[v, v] for v in q], probabilities=bounds)
        grid.append(
            prediction_row(group, t, q, p, report, bands["edges"][j], bands["qualified"][j])
        )
    coarse, fine = (class_joint(kernel, a, w) for kernel in kernels)
    _, lo, hi = risk_bounds(fine, coarse)
    return grid, coarse, fine, lo, hi, None
