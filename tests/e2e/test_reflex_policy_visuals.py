"""Capture the policy comparison at desktop and phone sizes using invented outcomes."""

from pathlib import Path

import pytest
from playwright.sync_api import expect
from reflex_policy_fixture import mock_policy
from test_reflex_abg import assert_tail_positions, policy_choice
from test_reflex_abg import policy_url as policy_url

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".pytest_tmp/visual-qa/reflex-policy"


@pytest.mark.parametrize(("layout", "width"), [("desktop", 1280), ("mobile", 375)])
def test_synthetic_policy_visuals(new_context, policy_url, layout, width):
    phone = layout == "mobile"
    context = new_context(
        viewport={"width": width, "height": 812 if phone else 900},
        is_mobile=phone,
        has_touch=phone,
        reduced_motion="reduce",
    )
    page = context.new_page()
    mock_policy(page, histogram=True)
    # The manuscript exhibit outside this section is remote and unrelated to these captures.
    page.route(
        "https://raw.githubusercontent.com/reblocke/tcco2-accuracy/**", lambda route: route.abort()
    )
    page.goto(policy_url, wait_until="domcontentloaded")
    exhibit = page.locator("#reflex-abg")
    expect(exhibit.locator("#synthetic-policy-notice")).to_contain_text("invented")
    expect(policy_choice(page, "cap_5")).to_be_checked()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for strategy in ("cap_5", "fixed_40_50", "abg_all"):
        choice = policy_choice(page, strategy)
        choice.check()
        expect(choice).to_be_checked()
        expect(exhibit.locator("#policy-histogram")).to_be_visible()
        expect(exhibit.locator("#policy-outcomes")).to_be_visible()
        for landmark in ("#policy-histogram", "#policy-regions", "#policy-outcomes"):
            bounds = exhibit.locator(landmark).bounding_box()
            assert bounds and bounds["x"] >= -1 and bounds["x"] + bounds["width"] <= width + 1
        if strategy != "abg_all":
            bars = exhibit.locator("#policy-histogram rect[data-bin]")
            colors = bars.evaluate_all("nodes => nodes.map(n => getComputedStyle(n).fill)")
            assert len(set(colors)) == 3
            overlays = exhibit.locator("#policy-histogram rect[data-error]")
            patterns = overlays.evaluate_all("nodes => nodes.map(n => getComputedStyle(n).fill)")
            assert len(set(patterns)) == 2 and all("url(" in pattern for pattern in patterns)
        assert_tail_positions(page)
        values = exhibit.locator("#policy-outcomes [data-metric] strong")
        expect(values).to_have_count(8)
        assert values.evaluate_all(
            "nodes => nodes.every(n => Number(getComputedStyle(n).fontWeight) >= 600 && n.getClientRects().length)"
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        exhibit.screenshot(path=OUTPUT / f"synthetic-policy-{layout}-{strategy}.png")

    # A shifted annotation still has the correct text and accessible name. Its final
    # position must remain inside the SVG and clear of the tallest bars.
    corner = exhibit.locator('#policy-histogram [data-tail="above"]')
    for transform in ("translate(20 0)", "translate(0 80)"):
        corner.evaluate("(node, t) => node.setAttribute('transform', t)", transform)
        with pytest.raises(AssertionError):
            assert_tail_positions(page)
    corner.evaluate("node => node.removeAttribute('transform')")
    assert_tail_positions(page)
