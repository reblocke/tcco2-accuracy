"""Shared full-support grid checks against the independent conditional reporting certificates."""

import numpy as np
from scipy.special import logsumexp

from tcco2_accuracy.pages_prediction import evidence_masks

CERTIFICATES = {
    "all": "d9551152c910abd4f8433f1bf3dc85322ca0d2a9a13f9f706e763074ff6f80a3",
    "icu": "962ad118358bdb9aae9d8724cb5ea6562905f3b6365d1c345b13c7b52f0b4ce5",
    "ed_inp": "cb37c6ba900d6303806a6ffc6cc59e7a568ed042150549f0349d73dfd9fa51a4",
    "pft": "798ca1d3fe0132eac8d8f09aadba4cb6ad3d5c01822577b26ad969fcddb8f895",
}


def check_splits(checks, groups):
    if (
        set(checks) != set(groups)
        or sum(v["passed"] for v in checks.values()) != 48
        or any(v["passed"] != v["separate_half_cut_checks"] for v in checks.values())
    ):
        raise ValueError("Incomplete saved split checks")


def qualified_rows(a, w, x, density, grid, certificates):
    for t, r, c in zip(range(20, 101), grid, certificates, strict=True):
        if t != r["tc"] or t != c["t"]:
            raise ValueError("Unordered reading")
        q = r["fine_q"]
        np.testing.assert_array_equal(q, c["q"])
        limits = c["limits"]
        p = np.array(r["ratios"][:2])
        delta = np.abs(p - np.array(r["coarse"][:2]))
        rad = 2 * np.array(r["se"][:2]) + delta
        np.testing.assert_allclose(100 * rad, c["tail_radius_pp"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(100 * delta, c["tail_quad_pp"], atol=1e-9, rtol=0)
        if not all(
            lo <= v <= hi and hi - lo <= 0.5 for (lo, hi), v in zip(limits, q, strict=True)
        ) or not np.all((rad <= 0.001) & (delta <= 0.0001)):
            raise ValueError("Numerical precision hold in audited release")
        bounds = np.column_stack((np.maximum(0, p - rad), np.minimum(1, p + rad))).tolist()
        report = dict(quantiles=limits, probabilities=bounds)
        ix = np.searchsorted(x, a - t)
        np.testing.assert_array_equal(x[ix], a - t)
        like = density[ix]
        joint = np.log(w) + np.log(like)
        mass = np.exp(joint - logsumexp(joint))
        np.testing.assert_array_equal(a[np.searchsorted(mass.cumsum(), [0.025, 0.5, 0.975])], q)
        np.testing.assert_allclose(
            evidence_masks(a, q, [45, 52]) @ mass, r["ratios"], atol=2e-10, rtol=0
        )
        yield t, q, p, report, like, mass
