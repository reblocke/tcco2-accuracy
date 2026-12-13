"""In-memory browser responses for the pooled policy UI. All values are invented."""

import hashlib
import json
import re

ASSET = "pooled-reflex-abg.json"
HISTOGRAM = "reflex-abg-histograms.json"
METRICS = (
    "referrals",
    "averted",
    "misses",
    "falsePositives",
    "trueNegatives",
    "truePositives",
    "abgPositive",
    "abgNegative",
)
# Additional invented outcomes use the same denominator as the four existing outcomes.
CLASSIFICATIONS = {
    "abg_all": ("0.0 0.0 0.0", "0.0 0.0 0.0", "37.1 40.0 42.8", "57.2 60.0 62.9"),
    "cap_1": ("12.4 13.6 14.2", "5.3 6.0 6.8", "32.2 34.0 36.4", "43.6 46.3 49.2"),
    "cap_5": ("24.3 25.5 26.8", "12.0 13.1 14.6", "24.2 26.5 27.4", "32.7 34.2 36.1"),
    "cap_10": ("32.2 33.4 35.8", "16.9 18.8 20.1", "18.0 20.5 23.0", "24.3 25.8 28.1"),
    "cap_15": ("37.2 39.4 41.0", "19.0 21.2 23.8", "16.1 17.9 19.4", "18.2 19.3 21.6"),
    "fixed_40_50": ("43.3 45.7 48.0", "26.5 28.0 30.5", "9.7 10.8 11.7", "10.3 11.9 13.0"),
    "fixed_35_55": ("36.9 39.2 40.7", "20.5 22.3 24.4", "15.6 17.2 18.3", "18.1 19.2 21.4"),
}
# Negative and positive cutoffs are inclusive. No empirical outputs enter this fixture.
STRATEGIES = (
    (
        "abg_all",
        None,
        None,
        ("100.0 100.0 100.0", "0.0 0.0 0.0", "0.00 0.00 0.00", "0.00 0.00 0.00"),
    ),
    ("cap_1", 27, 85, ("79.8 80.3 80.8", "19.2 19.7 20.2", "0.01 0.04 0.07", "0.02 0.06 0.09")),
    ("cap_5", 32, 71, ("59.4 60.7 62.0", "38.0 39.3 40.6", "0.15 0.21 0.30", "0.33 0.47 0.60")),
    ("cap_10", 36, 66, ("45.0 46.3 47.1", "52.9 53.7 55.0", "0.48 0.59 0.82", "0.67 0.92 1.14")),
    ("cap_15", 38, 61, ("36.1 37.2 38.8", "61.2 62.8 63.9", "0.75 0.94 1.07", "1.08 1.30 1.68")),
    (
        "fixed_40_50",
        39,
        51,
        ("21.2 22.7 23.6", "76.4 77.3 78.8", "1.03 1.16 1.28", "2.33 2.47 2.80"),
    ),
    (
        "fixed_35_55",
        34,
        56,
        ("34.3 36.4 37.7", "62.3 63.6 65.7", "0.35 0.46 0.64", "1.45 1.62 1.91"),
    ),
)


def synthetic_policy():
    return {
        "version": "pooled_reflex_abg_v2",
        "setting": "all",
        "policies": [
            {
                "id": name,
                "negative": [20, last] if last is not None else None,
                "positive": [first, 100] if first is not None else None,
                "outcomes": dict(
                    zip(
                        METRICS,
                        (metric.split() for metric in (*metrics, *CLASSIFICATIONS[name])),
                        strict=True,
                    )
                ),
            }
            for name, last, first, metrics in STRATEGIES
        ],
    }


def synthetic_histograms(pooled, pooled_sha256):
    groups = {}
    for offset, setting in enumerate(("all", "icu", "ed_inp", "pft")):
        rows = pooled["policies"] if setting == "all" else synthetic_policy()["policies"]
        if offset:
            for row in rows:
                if row["id"].startswith("cap_"):
                    if row["negative"]:
                        row["negative"][1] -= offset
                    if row["positive"]:
                        row["positive"][0] += offset
            rows[2]["outcomes"]["misses"] = [f"0.{offset}2", f"0.{offset}4", f"0.{offset}6"]
        totals = [70 + (index + offset * 7) % 9 * 5 + 3 * offset for index in range(83)]
        quotient, remainder = divmod(10000 - sum(totals), len(totals))
        totals = [total + quotient + (index < remainder) for index, total in enumerate(totals)]
        # An open-ended tail is larger than any ordinary bin; it must not set the plot scale.
        totals[0] += 420
        for index in range(1, 43):
            totals[index] -= 10
        group = {"total": totals}
        for key, side, divisor in (("missed", "negative", 4), ("falsePositive", "positive", 5)):
            group[key] = [
                totals[i] // divisor
                if (reading == 19 and side == "negative")
                or (reading == 101 and side == "positive")
                or any(row[side] and row[side][0] <= reading <= row[side][1] for row in rows)
                else None
                for i, reading in enumerate(range(19, 102))
            ]
        if offset:
            group["policies"] = rows
        groups[setting] = group
    return {
        "version": "reflex_abg_histograms_v2",
        "pooled_policy_sha256": pooled_sha256,
        "groups": groups,
    }


def mock_policy(
    page,
    *,
    document=None,
    response_bytes=None,
    status=200,
    pin_present=True,
    histogram=False,
    histogram_transform=None,
    histogram_response=None,
):
    """Pin invented responses on this page and allow independent data failures."""
    document = synthetic_policy() if document is None else document
    payload = json.dumps(document, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if histogram:
        histogram_document = synthetic_histograms(document, digest)
        if histogram_transform:
            histogram_transform(histogram_document)
        histogram_payload = json.dumps(histogram_document, separators=(",", ":")).encode()

    def install_pin(route):
        response = route.fetch()
        html = response.text()

        def pin(match):
            hashes = json.loads(match[2])
            if pin_present:
                hashes[ASSET] = digest
            else:
                hashes.pop(ASSET, None)
            if histogram:
                hashes[HISTOGRAM] = hashlib.sha256(histogram_payload).hexdigest()
            else:
                hashes.pop(HISTOGRAM, None)
            return match[1] + json.dumps(hashes) + match[3]

        html, count = re.subn(
            r'(<script type="application/json" id="lookup-hashes">)(.*?)(</script>)',
            pin,
            html,
            flags=re.S,
        )
        assert count == 1
        html, count = re.subn(
            r'(<section\b[^>]*\bid="reflex-abg"[^>]*>)',
            r'\1<p id="synthetic-policy-notice">Synthetic test fixture · invented policy outcomes</p>',
            html,
        )
        assert count == 1
        route.fulfill(response=response, body=html)

    for name in ("index.html", "research.html"):
        page.route("**/" + name, install_pin)
    page.route(
        "**/assets/data/" + ASSET,
        lambda route: route.fulfill(
            status=status,
            content_type="application/json",
            body=payload if response_bytes is None else response_bytes,
        ),
    )
    if histogram:
        page.route(
            "**/assets/data/" + HISTOGRAM,
            lambda route: route.fulfill(
                content_type="application/json",
                body=histogram_payload if histogram_response is None else histogram_response,
            ),
        )
        return histogram_document
    return None
