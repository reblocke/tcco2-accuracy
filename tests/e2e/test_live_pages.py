"""Smoke-test the deployed Pages app against the approved releases in this checkout."""

import json
import os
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
    page.set_viewport_size({"width": width, "height": 900})

    with (
        page.expect_response(ASSETS + LOOKUP) as lookup_response,
        page.expect_response(ASSETS + PLOTS) as plot_response,
        page.expect_response(ASSETS + POLICY) as policy_response,
    ):
        response = page.goto(SITE, wait_until="domcontentloaded")
        assert response.ok
    check_asset(lookup_response.value, LOOKUP)
    check_asset(plot_response.value, PLOTS)
    check_asset(policy_response.value, POLICY)
    expect(page.get_by_role("heading", level=1)).to_have_text(
        "PaCO₂ prediction from observed TcCO₂"
    )
    expect(page.locator("#explainer-distribution .likelihood-line")).to_be_visible()
    expect(page.locator("#explainer-reading")).to_have_value("47")
    expect(page.locator("#explainer-interval")).to_have_text(interval(all_settings))
    expect(page.locator("#explainer-overview")).to_be_visible()
    page.locator("#explainer-setting").select_option("pft")
    expect(page.locator("#explainer-interval")).to_have_text(interval(ambulatory))
    expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()

    policy_url = SITE + "#reflex-abg"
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
    expect(page.locator("#policy-strip")).to_be_visible()
