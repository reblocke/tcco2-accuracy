"""Check policy calls, rounded outcomes and SVG projections through the public research route."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect
from reflex_policy_fixture import ASSET, mock_policy, synthetic_policy

from scripts.stage_web_python import stage_web_python
from scripts.visual_qa import _serve_web

ROOT = Path(__file__).resolve().parents[2]
STRIP = "#policy-strip"
OUTCOMES = "#policy-outcomes"
METRIC_LABELS = {
    "referrals": "ABG referrals",
    "averted": "ABGs potentially averted",
    "misses": "Missed arterial positives",
    "falsePositives": "False-positive calls",
}


@pytest.fixture(scope="module")
def policy_url(tmp_path_factory):
    directory = tmp_path_factory.mktemp("reflex-pages")
    site = directory / "tcco2-accuracy"
    shutil.copytree(ROOT / "web", site, ignore=shutil.ignore_patterns("py", "data"))
    stage_web_python(ROOT, web_dir=site)
    with _serve_web(directory) as url:
        yield url + "/tcco2-accuracy/index.html"


def policy_choice(page, strategy):
    return page.locator(f'input[name="policy-strategy"][value="{strategy}"]')


def policy_range_label(page, strategy):
    return page.locator(f'label:has(input[value="{strategy}"]) .policy-choice-range')


@pytest.mark.parametrize("width", [1280, 375])
def test_public_policy_release_on_pages_subpath(browser, policy_url, width):
    # Read the approved artifact independently. The browser reaches the static site without routes.
    published = (ROOT / "models/pages" / ASSET).read_bytes()
    rows = json.loads(published)["policies"]
    # The public screenshots from visual QA are the review evidence for this release.
    # Keep response bodies out of replay archives; synthetic tests exercise the same UI with traces.
    with browser.new_context(viewport={"width": width, "height": 820}) as context:
        page = context.new_page()
        requests = []
        page.on("request", lambda request: requests.append((request.method, request.url)))
        policy_asset_url = policy_url.replace("index.html", "assets/data/" + ASSET)
        with page.expect_response(policy_asset_url) as result:
            page.goto(policy_url)
        assert result.value.ok
        assert hashlib.sha256(result.value.body()).digest() == hashlib.sha256(published).digest()
        expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        expect(policy_choice(page, "cap_5")).to_be_checked()
        expect(page.locator(STRIP)).to_be_visible()
        expect(page.locator(OUTCOMES)).to_be_visible()
        expect(page.locator("#policy-view")).to_be_visible()
        assert [request for request in requests if request[1].endswith(ASSET)] == [
            ("GET", policy_asset_url)
        ]
        radios = page.get_by_role("group", name="Reflex ABG strategy").get_by_role("radio")
        assert radios.evaluate_all("items => items.map(item => item.value)") == [
            row["id"] for row in rows
        ]
        for row in rows:
            if not row["id"].startswith("cap_"):
                continue
            _, lower, upper = next(run for run in region_runs(row) if run[0] == "refer")
            label = policy_range_label(page, row["id"])
            expect(label).to_have_text(f"ABG at {lower}–{upper} mmHg")
            expect(label).to_be_visible()
            bounds = label.bounding_box()
            assert bounds and bounds["x"] >= 0 and bounds["x"] + bounds["width"] <= width

        prediction_assets = {url.split("/")[-1] for _, url in requests if "/assets/data/" in url}
        assert prediction_assets == {"conditional-lookup.json", "prediction-plots.json", ASSET}
        page.fill("#explainer-reading", "65")
        page.select_option("#explainer-setting", "pft")
        loaded = list(requests)
        context.set_offline(True)
        for row in rows:
            choice = policy_choice(page, row["id"])
            choice.check()
            expect(choice).to_be_checked()
            for metric, label in METRIC_LABELS.items():
                result = page.locator(OUTCOMES + f' [data-metric="{metric}"]')
                lower, median, upper = row["outcomes"][metric]
                expect(result).to_contain_text(label)
                numbers = re.findall(
                    r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])",
                    result.locator(".policy-value").inner_text(),
                )
                assert numbers == [v for v in (median, lower, upper) if v is not None]
            assert_strip(page, row)
            assert_marks(page, row)
        expect(page.locator("#explainer-reading")).to_have_value("65")
        expect(page.locator("#explainer-setting")).to_have_value("pft")
        page.click("#explainer-reset")
        expect(policy_choice(page, rows[-1]["id"])).to_be_checked()
        assert requests == loaded


def region_runs(row):
    runs = []
    for display in range(20, 101):
        call = "refer"
        for candidate in ("negative", "positive"):
            interval = row[candidate]
            if interval and interval[0] <= display <= interval[1]:
                call = candidate
        if not runs or runs[-1][0] != call:
            runs.append([call, display, display])
        else:
            runs[-1][2] = display
    return runs


# Include transforms on the marks themselves when inverting screen coordinates.
STRIP_GEOMETRY = """svg => {
  const view = svg.viewBox.baseVal, toView = svg.getScreenCTM().inverse();
  const x = (rect, v) => new DOMPoint(v, rect.y.baseVal.value)
    .matrixTransform(rect.getScreenCTM()).matrixTransform(toView).x;
  return {
    view: [view.x,view.width], renderedWidth: svg.getBoundingClientRect().width,
    regions: [...svg.querySelectorAll('rect[data-call]')].map(rect => {
      const left = rect.x.baseVal.value;
      return [rect.dataset.call, x(rect,left), x(rect,left+rect.width.baseVal.value)];
    })
  };
}"""

# Read the shared visible axis independently of the SVG. Detecting a correct cx
# within a misaligned or reversed track requires these physical tick positions.
OUTCOME_GEOMETRY = """svg => {
  const labels = [...document.querySelectorAll('.policy-outcome-scale span')];
  const ticks = labels.map(n => {
    const r = n.getBoundingClientRect();
    return [Number(n.textContent),r.left+r.width/2];
  });
  const x = (node, px, py) => new DOMPoint(px,py).matrixTransform(node.getScreenCTM()).x;
  const circle = svg.querySelector('circle'), line = svg.querySelector('line.policy-ci');
  const circleBox = circle.getBoundingClientRect();
  return {
    ticks, size:[circleBox.width,circleBox.height],
    median:x(circle,circle.cx.baseVal.value,circle.cy.baseVal.value),
    limits:line ? [x(line,line.x1.baseVal.value,line.y1.baseVal.value),
                   x(line,line.x2.baseVal.value,line.y2.baseVal.value)] : null
  };
}"""


def assert_strip(page, row):
    geometry = page.locator(STRIP).evaluate(STRIP_GEOMETRY)
    assert geometry["view"] == [0, 810] and geometry["renderedWidth"] > 0
    ticks = page.locator(".policy-ticks span").evaluate_all("""labels => {
      const axis = document.querySelector("#policy-strip").getScreenCTM();
      return labels.map(label => {
        const reading = Number(label.textContent);
        const loc = label.getBoundingClientRect();
        const expected = new DOMPoint(5 + 10 * (reading - 20), 0).matrixTransform(axis);
        return [reading, loc.left + loc.width / 2 - expected.x];
      });
    }""")
    assert [reading for reading, _ in ticks] == [20, 40, 60, 80, 100]
    assert all(abs(error) < 1 for _, error in ticks)
    runs = region_runs(row)
    regions = sorted(geometry["regions"], key=lambda region: region[1])
    assert len(regions) == len(runs)
    descriptions = {"negative": "Negative call", "refer": "Obtain ABG", "positive": "Positive call"}
    expect(page.locator("#policy-view")).to_contain_text(
        re.compile(r"below 20 or above 100 mmHg.*?refer.*?ABG", re.I)
    )
    for (call, x1, x2), (expected, first, last) in zip(regions, runs, strict=True):
        assert call == expected
        assert [x1, x2] == pytest.approx([(first - 20) * 10, (last - 19) * 10], abs=1e-5)
        limits = (
            rf"\b{first}\b" if first == last else rf"\b{first}\s*(?:–|—|-|to|through)\s*{last}\b"
        )
        key = page.locator("#policy-regions > *").filter(has_text=descriptions[call])
        expect(key).to_contain_text(re.compile(limits, re.I))
    for call in descriptions.keys() - {run[0] for run in runs}:
        key = page.locator("#policy-regions > *").filter(has_text=descriptions[call])
        expect(key).to_contain_text(re.compile(r"none|no displays", re.I))


def assert_marks(page, row):
    for metric, (lo, median, hi) in row["outcomes"].items():
        result = page.locator(OUTCOMES + f' [data-metric="{metric}"]')
        expect(result.locator("svg circle")).to_be_visible()
        geometry = result.locator("svg").evaluate(OUTCOME_GEOMETRY)
        assert [tick for tick, _ in geometry["ticks"]] == [0, 50, 100]
        left, middle, right = [x for _, x in geometry["ticks"]]
        assert right > left and (left + right) / 2 == pytest.approx(middle, abs=0.1)
        assert geometry["size"] == pytest.approx([8, 8], abs=0.2)

        def position(per_100):
            return left + (right - left) * float(per_100) / 100

        assert geometry["median"] == pytest.approx(position(median), abs=0.12)
        if lo is None or hi is None:
            assert geometry["limits"] is None
        else:
            assert geometry["limits"] == pytest.approx([position(lo), position(hi)], abs=0.12)


def test_mobile_controls_and_sections_are_independent(new_context, policy_url):
    with new_context(viewport={"width": 375, "height": 820}, is_mobile=True, has_touch=True) as ctx:
        page = ctx.new_page()
        mock_policy(page)
        requested = []
        page.on("request", lambda request: requested.append((request.method, request.url)))
        page.goto(policy_url)
        expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        baseline = policy_choice(page, "cap_5")
        expect(baseline).to_be_checked()
        expect(page.locator("#policy-view")).to_be_visible()
        before = list(requested)
        ctx.set_offline(True)
        baseline.focus()
        page.keyboard.press("ArrowRight")
        expect(policy_choice(page, "cap_10")).to_be_checked()
        final = policy_choice(page, "fixed_35_55")
        final.tap()
        expect(final).to_be_checked()
        expect(page.locator("#explainer-reading")).to_have_value("47")
        expect(page.locator("#explainer-setting")).to_have_value("all")
        strip = page.locator(STRIP).inner_html()
        results = page.locator(OUTCOMES).inner_text()
        assert_strip(page, synthetic_policy()["policies"][-1])
        assert_marks(page, synthetic_policy()["policies"][-1])
        page.fill("#explainer-reading", "65")
        page.select_option("#explainer-setting", "pft")
        page.locator("#explainer-tails").get_by_role("button", name="Highlight ≥52 mmHg").click()
        expect(final).to_be_checked()
        assert strip == page.locator(STRIP).inner_html()
        assert results == page.locator(OUTCOMES).inner_text()
        policy_choice(page, "cap_1").check()
        expect(page.locator("#explainer-reading")).to_have_value("65")
        expect(page.locator("#explainer-setting")).to_have_value("pft")
        expect(page.locator("#explainer-tails button[aria-pressed=true]")).to_have_accessible_name(
            "Highlight ≥52 mmHg"
        )
        assert requested == before
        assert not urlsplit(page.url).query
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.evaluate("!localStorage.length && !sessionStorage.length")


@pytest.mark.parametrize(
    ("failure", "status"), [("incorrect hash", 200), ("missing file", 404), ("invalid schema", 200)]
)
def test_bad_policy_keeps_prediction(page, policy_url, failure, status):
    document = synthetic_policy()
    if failure == "invalid schema":
        document["policies"][1]["id"] = "abg_all"
    payload = b"{}" if failure == "incorrect hash" else None
    mock_policy(page, document=document, response_bytes=payload, status=status)
    page.goto(policy_url)
    expect(page.locator("#policy-status")).to_contain_text(
        re.compile("unavailable|could not|verif|fail", re.I)
    )
    expect(page.locator("#policy-view")).to_be_hidden()
    expect(page.locator("#reflex-abg a[href*='referral-tables']")).to_be_visible()
    page.select_option("#explainer-setting", "pft")
    page.fill("#explainer-reading", "47")
    expect(page.locator("#explainer-interval")).to_have_text("37 to 52 mmHg")


def test_policy_survives_bad_prediction_and_preserves_partial_intervals(page, policy_url):
    document = synthetic_policy()
    row = document["policies"][1]
    row["negative"] = None
    row["positive"] = [100, 100]
    row["outcomes"]["misses"][0] = None
    row["outcomes"]["falsePositives"][2] = None
    singleton, empty = document["policies"][2:4]
    singleton["negative"], singleton["positive"] = [20, 49], [51, 100]
    empty["negative"], empty["positive"] = [20, 49], [50, 100]
    mock_policy(page, document=document)
    page.route("**/assets/data/conditional-lookup.json", lambda route: route.fulfill(body=b"{}"))
    page.goto(policy_url)
    expect(page.locator("#explainer-status")).to_contain_text(re.compile("verif|unavailable", re.I))
    expect(policy_range_label(page, row["id"])).to_have_text("ABG at 20–99 mmHg")
    expect(policy_range_label(page, singleton["id"])).to_have_text("ABG at 50 mmHg")
    expect(policy_range_label(page, empty["id"])).to_have_text("ABG outside 20–100 mmHg")
    policy_choice(page, row["id"]).check()
    assert_strip(page, row)
    assert_marks(page, row)
    for metric in ("misses", "falsePositives"):
        value = page.locator(OUTCOMES + f' [data-metric="{metric}"] .policy-value')
        expect(value).to_contain_text(
            re.compile("unavailable|unreported|not (available|reported|released)", re.I)
        )
        for number in filter(None, row["outcomes"][metric]):
            expect(value).to_contain_text(number)


@pytest.mark.parametrize("javascript", [True, False])
def test_static_exhibits_remain_available(browser, policy_url, javascript):
    with browser.new_context(java_script_enabled=javascript) as context:
        page = context.new_page()
        if javascript:
            # Simulate a version of the public page without the policy release.
            mock_policy(page, pin_present=False)
        requested = []
        page.on("request", lambda request: requested.append(request.url))
        page.goto(policy_url)
        if javascript:
            expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        expect(page.locator("#policy-view")).to_be_hidden()
        expect(page.locator("#reflex-abg a[href*='referral-tables']")).to_be_visible()
        assert not any(url.endswith(ASSET) for url in requested)


def test_wrong_graphics_fail_even_with_correct_numbers(page, policy_url):
    doc = synthetic_policy()
    mock_policy(page, document=doc)
    page.goto(policy_url)
    row = next(r for r in doc["policies"] if r["id"] == "fixed_40_50")
    policy_choice(page, row["id"]).check()
    assert_strip(page, row)
    assert_marks(page, row)
    for selector, check, transform in [
        (STRIP + " rect[data-call=refer]", assert_strip, "translate(10)"),
        (OUTCOMES + ' [data-metric="misses"] circle', assert_marks, "translate(5)"),
        (OUTCOMES + ' [data-metric="referrals"] line.policy-ci', assert_marks, "scale(0.8 1)"),
    ]:
        mark = page.locator(selector)
        original = mark.get_attribute("transform")
        mark.evaluate("(n,t) => n.setAttribute('transform',t)", transform)
        with pytest.raises(AssertionError):
            check(page, row)
        if original is None:
            mark.evaluate("n => n.removeAttribute('transform')")
        else:
            mark.evaluate("(n,t) => n.setAttribute('transform',t)", original)
        check(page, row)
