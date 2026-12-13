"""Smoke-test the deployed Pages app against the approved releases in this checkout."""

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path

import pytest
from playwright.sync_api import expect

from tcco2_accuracy.core.conditional_reporting import display_range

pytestmark = pytest.mark.skipif(
    os.environ.get("TCCO2_LIVE_PAGES") != "1",
    reason="Set TCCO2_LIVE_PAGES=1 to check the public deployment",
)

SITE = "https://reblocke.github.io/tcco2-accuracy/"
APPROVED = Path(__file__).resolve().parents[2] / "models/pages"
ASSETS = SITE + "assets/data/"
LOOKUP = "conditional-lookup.json"
PLOTS = "prediction-plots.json"
POLICY = "pooled-reflex-abg.json"
HISTOGRAM = "reflex-abg-histograms.json"
CONTRACT = APPROVED.parents[1] / "docs/data_release_contract.json"


def check_asset(response, name):
    assert response.ok, f"{name} returned HTTP {response.status}"
    assert response.body() == (APPROVED / name).read_bytes(), (
        f"Deployed {name} differs from the reviewed file in this checkout"
    )


def interval(report):
    lower, _, upper = map(display_range, report["quantiles"])
    return f"{lower} to {upper} mmHg"


@pytest.mark.parametrize("width", [1280, 390], ids=["desktop", "mobile"])
def test_live_calculator_and_research_companion(page, width):
    groups = json.loads((APPROVED / LOOKUP).read_bytes())["groups"]
    all_settings = groups["all"]["rows"][47 - 20]["report"]
    ambulatory = groups["pft"]["rows"][47 - 20]["report"]
    policies = json.loads((APPROVED / POLICY).read_bytes())["policies"]
    has_histogram = bool(json.loads(CONTRACT.read_bytes()).get("reflex_abg_histograms"))
    page.set_viewport_size({"width": width, "height": 900})

    names = [LOOKUP, PLOTS, POLICY] + ([HISTOGRAM] if has_histogram else [])
    with ExitStack() as stack:
        responses = {n: stack.enter_context(page.expect_response(ASSETS + n)) for n in names}
        response = page.goto(SITE, wait_until="domcontentloaded")
        assert response.ok
    for name, response in responses.items():
        check_asset(response.value, name)
    expect(page.get_by_role("heading", level=1)).to_have_text(
        "PaCO₂ prediction from observed TcCO₂"
    )
    expect(page.locator("#explainer-distribution .likelihood-line")).to_be_visible()
    expect(page.locator("#explainer-reading")).to_have_value("47")
    expect(page.locator("#explainer-interval")).to_have_text(interval(all_settings))
    expect(page.locator("#explainer-overview")).to_be_visible()
    expect(page.locator("#policy-regions")).to_contain_text("39–60")
    page.locator("#explainer-setting").select_option("pft")
    expect(page.locator("#explainer-interval")).to_have_text(interval(ambulatory))
    expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
    if has_histogram:
        histograms = json.loads((APPROVED / HISTOGRAM).read_bytes())["groups"]
        expected = next(r for r in histograms["pft"]["policies"] if r["id"] == "cap_5")
        expect(page.locator("#policy-histogram rect[data-bin]")).to_have_count(81)
        expect(page.locator("#policy-setting")).to_contain_text("Ambulatory")
        neg, pos = expected["negative"], expected["positive"]
        lo, hi = neg[1] + 1 if neg else 20, pos[0] - 1 if pos else 100
        expect(page.locator("#policy-regions")).to_contain_text(f"{lo}–{hi}")
        page.locator("#explainer-reading").fill("58")
        expect(page.locator("#policy-histogram [data-selected-reading]")).to_have_attribute(
            "data-selected-reading", "58"
        )
        page.locator('#policy-strategy input[value="fixed_40_50"]').check()
        fixed = next(r for r in histograms["pft"]["policies"] if r["id"] == "fixed_40_50")
        expect(page.locator("#policy-regions .policy-key")).to_have_text(
            ["Negative call · <40 mmHg", "Obtain ABG · 40–50 mmHg", "Positive call · >50 mmHg"]
        )
        expect(page.locator("#policy-outcomes p").first).to_have_text(
            re.compile(r"^This policy obtains a confirmatory ABG when TcCO₂ is 40–50 mmHg\.")
        )
        for metric, (low, median, high) in fixed["outcomes"].items():
            value = page.locator(f'#policy-outcomes [data-metric="{metric}"] strong')
            expect(value).to_contain_text(median)
            if low is not None and high is not None:
                expect(value).to_have_text(f"{median} ({low}–{high})")
        for side, index, decision in [
            ("below", 0, "Negative call"),
            ("above", -1, "Positive call"),
        ]:
            tail = page.locator(f'#policy-histogram #policy-tail-totals [data-tail="{side}"]')
            expect(tail).to_contain_text(f"{histograms['pft']['total'][index] / 100:.2f} per 100")
            expect(tail).to_contain_text(decision)
        page.locator('#policy-strategy input[value="abg_all"]').check()
        expect(page.locator("#policy-regions .policy-key")).to_have_text(
            ["Negative call · None", "Obtain ABG · All readings", "Positive call · None"]
        )
        expect(page.locator("#policy-outcomes")).to_contain_text(
            "This policy obtains a confirmatory ABG for every usable TcCO₂ reading."
        )
        expect(page.locator("#policy-histogram #policy-tail-totals [data-tail]")).to_have_text(
            [re.compile(r".*Obtain ABG"), re.compile(r".*Obtain ABG")]
        )
    else:
        expect(page.locator("#policy-status")).to_contain_text(
            "Policy results for Ambulatory are unavailable."
        )
        expect(page.locator("#policy-view")).to_be_hidden()
    page.locator("#explainer-setting").select_option("all")
    expect(page.locator("#policy-setting")).to_have_text("All settings")
    expect(page.locator("#policy-outcomes")).to_be_visible()

    policy_url = SITE + "#reflex-abg"
    # Open the deep link as a fresh visit after exercising the subgroup strategy.
    page.goto("about:blank")
    page.goto(policy_url)
    expect(page).to_have_url(policy_url)
    expect(page.locator("#policy-view")).to_be_visible()
    choices = page.locator("#policy-strategy").get_by_role("radio")
    assert choices.evaluate_all("radios => radios.map(r => r.value)") == [
        row["id"] for row in policies
    ]
    expect(page.locator('#policy-strategy input[value="cap_5"]')).to_be_checked()
    page.locator('#policy-strategy input[value="fixed_40_50"]').check()
    expect(page.locator("#policy-regions")).to_contain_text("40–50")
    expect(page.locator("#policy-outcomes [data-metric='misses']")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
        "Companion overflows"
    )

    page.get_by_role("link", name="Quick calculator", exact=True).click()
    expect(page).to_have_url(SITE + "calculator.html")
    reading = page.locator("#lookup-tc")
    expect(reading).to_have_value("")
    reading.fill("47")
    expect(page.locator("#lookup-bounds")).to_have_text(interval(all_settings))
    expect(page.locator("#lookup-estimates")).to_have_text(
        f"Median {display_range(all_settings['quantiles'][1])} mmHg"
    )
    expect(page.locator("#lookup-tails .tail-value")).to_have_text(
        [display_range(bounds, percent=True) for bounds in all_settings["probabilities"]]
    )
    expect(page.locator("#lookup-chart .posterior-line")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
        "Calculator overflows"
    )
    page.get_by_role("link", name="Research companion", exact=True).click()
    expect(page).to_have_url(SITE)
    expect(page.locator("#explainer-reading")).to_have_value("47")

    legacy_url = SITE + "research.html#reflex-abg"
    page.goto(legacy_url)
    expect(page).to_have_url(legacy_url)
    expect(page.locator("#policy-histogram" if has_histogram else "#policy-strip")).to_be_visible()
