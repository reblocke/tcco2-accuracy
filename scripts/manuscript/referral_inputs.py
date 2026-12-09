"""Load one authenticated pair of rounded-display arrays and their risk certificate."""

from pathlib import Path

import numpy as np
from private_inputs import digest as file_sha

from tcco2_accuracy.core.referral_policy import DISPLAY, display_policy

GROUPS = {
    "all": "All settings",
    "icu": "Critical Care Billing",
    "ed_inp": "ED/noncritical inpatient",
    "pft": "Ambulatory",
}
CAPS = (0.01, 0.05, 0.1)


def load_group(cache, group, entry):
    from referral_analysis import check_numerical_sources

    if entry.get("precision_code") != file_sha(Path(__file__).with_name("referral_precision.py")):
        raise ValueError("Rounded risk certificate has a different precision implementation")
    path = cache / (group + "-bin-certificate.npz")
    if file_sha(path) != entry["output"]:
        raise ValueError("Rounded risk certificate digest differs")
    with np.load(path) as cert:
        n = int(cert["per_chain"])
        q, lo, hi = [cert[k] for k in ("q", "lower", "upper")]
        noise = {
            "max_numerical_radius_pp": float(100 * np.maximum(q - lo, hi - q).max()),
            "max_quadrature_change_pp": float(100 * cert["quadrature"].max()),
        }
    arrays = []
    for order in (32, 64):
        f = cache / f"{group}-{n}-{order}.npy"
        receipt = entry["sources"][str(order)]
        check_numerical_sources(receipt)
        if file_sha(f) != receipt["output"]:
            raise ValueError("Draw-level bin file differs from certificate source")
        arrays.append(np.load(f, mmap_mode="r"))
    return *arrays, q, lo, hi, noise


def validate_inputs(joint, coarse, q, lo, hi, entry, reference):
    if (
        joint.ndim != 4
        or joint.shape[0] != 4
        or joint.shape[-2:] != (2, 83)
        or coarse.shape != joint.shape
    ):
        raise ValueError("Expected paired four-chain, two-class, 83-bin arrays")
    if not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi):
        raise ValueError("Risk certificate must contain finite enclosed risks")
    for array in (joint, coarse):
        if not np.isfinite(array).all() or array.min() < 0:
            raise ValueError("Expected finite nonnegative joint masses")
        np.testing.assert_allclose(array.sum(axis=(-1, -2)), 1, rtol=0, atol=3e-13)
    sources = entry["sources"]
    paired_keys = ("theta", "prior", "manifest", "selection", "per_chain")
    for key in paired_keys:
        if sources["32"]["inputs"][key] != sources["64"]["inputs"][key]:
            raise ValueError("Quadrature caches do not use common inputs and draws")
    for order in (32, 64):
        if (
            sources[str(order)]["inputs"]["order"] != order
            or sources[str(order)]["inputs"]["per_chain"] != joint.shape[1]
        ):
            raise ValueError("Draw receipt shape or quadrature order differs")
    if reference["source_certificate"] != entry["output"]:
        raise ValueError("Equal-policy reference differs from the risk certificate")


def tolerance_knots(lo, hi):
    return np.unique(np.r_[CAPS, np.maximum.accumulate(hi), np.maximum.accumulate(1 - lo[::-1])])


def equal_schedule(lo, hi, knots, maximum):
    schedule = {(19, 101): []}
    for knot in knots[(knots >= 0) & (knots < maximum)]:
        cuts = display_policy(lo, hi, np.nextafter(knot, np.inf))
        schedule.setdefault(cuts, []).append(float(100 * knot))
    exploratory_cuts = display_policy(lo, hi, maximum)
    exploratory_percent = 100 * maximum
    schedule.setdefault(exploratory_cuts, []).append(exploratory_percent)

    return schedule, exploratory_cuts


def numerical_holds(lo, hi, negative, positive, cuts):
    optimistic_low = display_policy(hi, lo, negative)[0]
    optimistic_high = display_policy(hi, lo, positive)[1]
    return {
        "negative": [
            int(k)
            for i, k in enumerate(DISPLAY)
            if cuts[0] < k <= optimistic_low and lo[i] <= negative < hi[i]
        ],
        "positive": [
            int(k)
            for i, k in enumerate(DISPLAY)
            if optimistic_high <= k < cuts[1] and lo[i] < 1 - positive <= hi[i]
        ],
    }
