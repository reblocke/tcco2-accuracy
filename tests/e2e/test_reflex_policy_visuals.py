"""Capture the policy comparison at desktop and phone sizes using invented outcomes."""

import base64
from pathlib import Path

import pytest
from playwright.sync_api import expect
from reflex_policy_fixture import mock_policy
from test_reflex_abg import policy_choice
from test_reflex_abg import policy_url as policy_url

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".pytest_tmp/visual-qa/reflex-policy"


def assert_painted_medians(page, exhibit):
    # With ABG-for-all each credible interval collapses to its median. Every dot must still
    # produce a visible footprint at the edge of its scale in the browser's final pixels.
    for row in exhibit.locator("#policy-outcomes [data-metric]").all():
        rendered = row.screenshot()
        without = row.screenshot(style="#policy-outcomes circle {visibility: hidden !important}")
        screenshots = [base64.b64encode(png).decode("ascii") for png in (rendered, without)]
        painted = page.evaluate(
            """async images => {
                async function pixels(encoded) {
                    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
                    const image = await createImageBitmap(new Blob([bytes], {type: "image/png"}));
                    const canvas = new OffscreenCanvas(image.width, image.height);
                    const context = canvas.getContext("2d");
                    context.drawImage(image, 0, 0);
                    return context.getImageData(0, 0, image.width, image.height).data;
                }
                const [visible, hidden] = await Promise.all(images.map(pixels));
                let count = 0;
                for (let i = 0; i < visible.length; i += 4) {
                    if (Math.abs(visible[i] - hidden[i]) > 32) count++;
                }
                return count;
            }""",
            screenshots,
        )
        assert painted >= 20, f"{row.get_attribute('data-metric')} median changed {painted} pixels"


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
            expect(exhibit.locator("#policy-outcomes .policy-ci").first).not_to_have_css(
                "stroke", "none"
            )
        else:
            assert_painted_medians(page, exhibit)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        exhibit.screenshot(path=OUTPUT / f"synthetic-policy-{layout}-{strategy}.png")
