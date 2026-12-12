"""In-memory browser responses for the pooled policy UI. All values are invented."""

import hashlib
import json
import re

ASSET = "pooled-reflex-abg.json"
METRICS = ("referrals", "averted", "misses", "falsePositives")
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
        "version": "pooled_reflex_abg_v1",
        "setting": "all",
        "policies": [
            {
                "id": name,
                "negative": [20, last] if last is not None else None,
                "positive": [first, 100] if first is not None else None,
                "outcomes": dict(zip(METRICS, (metric.split() for metric in metrics), strict=True)),
            }
            for name, last, first, metrics in STRATEGIES
        ],
    }


def mock_policy(page, *, document=None, response_bytes=None, status=200, pin_present=True):
    """Pin the fixture bytes on this page. Override the response to exercise failed verification."""
    document = synthetic_policy() if document is None else document
    payload = json.dumps(document, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()

    def install_pin(route):
        response = route.fetch()
        html = response.text()

        def pin(match):
            hashes = json.loads(match[2])
            if pin_present:
                hashes[ASSET] = digest
            else:
                hashes.pop(ASSET, None)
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
