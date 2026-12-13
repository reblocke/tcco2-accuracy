"""Check policy calls, rounded outcomes and SVG projections through the public research route."""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect
from reflex_policy_fixture import ASSET, HISTOGRAM, mock_policy, synthetic_policy

from scripts.stage_web_python import stage_web_python
from scripts.visual_qa import _serve_web

ROOT = Path(__file__).resolve().parents[2]
STRIP = "#policy-strip"
HIST = "#policy-histogram"
OUTCOMES = "#policy-outcomes"
METRIC_LABELS = {
    "referrals": "call for an ABG in",
    "averted": "would avoid",
    "trueNegatives": "correctly rule out hypercapnia in",
    "misses": "miss it in",
    "truePositives": "correctly identify hypercapnia in",
    "falsePositives": "give a false-positive result in",
    "abgPositive": "show hypercapnia in",
    "abgNegative": "rule it out in",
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
    contract = json.loads((ROOT / "docs/data_release_contract.json").read_text())
    release = contract.get("reflex_abg_histograms")
    groups = json.loads((ROOT / release["source"]).read_bytes())["groups"] if release else None
    # The public screenshots from visual QA are the review evidence for this release.
    # Keep response bodies out of replay archives; synthetic tests exercise the same UI with traces.
    with browser.new_context(viewport={"width": width, "height": 820}) as context:
        page = context.new_page()
        requests = []
        page.on("request", lambda request: requests.append((request.method, request.url)))
        policy_asset_url = policy_url.replace("index.html", "assets/data/" + ASSET)
        with page.expect_response(policy_asset_url) as result:
            page.goto(policy_url, wait_until="domcontentloaded")
        assert result.value.ok
        assert hashlib.sha256(result.value.body()).digest() == hashlib.sha256(published).digest()
        expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        expect(policy_choice(page, "cap_5")).to_be_checked()
        expect(page.locator(HIST if groups else STRIP)).to_be_visible()
        expect(page.locator(STRIP if groups else HIST)).to_be_hidden()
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
        expected_assets = {"conditional-lookup.json", "prediction-plots.json", ASSET}
        if groups:
            expected_assets.add(HISTOGRAM)
        assert prediction_assets == expected_assets
        page.fill("#explainer-reading", "65")
        loaded = list(requests)
        context.set_offline(True)
        if groups:
            page.get_by_text("Values by TcCO₂ display", exact=True).click()
            table = page.get_by_role("table", name=re.compile("Posterior means per 100"))
            for setting, group in groups.items():
                page.select_option("#explainer-setting", setting)
                expect(page.locator("#policy-setting")).to_have_text(
                    page.locator("#explainer-setting option:checked").inner_text()
                )
                for row in rows if setting == "all" else group["policies"]:
                    choice = policy_choice(page, row["id"])
                    choice.check()
                    expect(choice).to_be_checked()
                    assert_histogram(page, group, row, 65)
                    assert_bin_table(table, group, row)
                    assert_outcomes(page, row)
        else:
            for row in rows:
                policy_choice(page, row["id"]).check()
                assert_strip(page, row)
                assert_outcomes(page, row)
            page.select_option("#explainer-setting", "pft")
            expect(page.locator("#policy-view")).to_be_hidden()
            expect(page.locator("#policy-status")).to_contain_text("Ambulatory")
            expect(page.locator("#policy-status")).to_contain_text("All settings")
        expect(page.locator("#explainer-reading")).to_have_value("65")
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


def assert_policy_legend(page, row):
    runs = region_runs(row)
    referral = next(((lo, hi) for call, lo, hi in runs if call == "refer"), None)
    if row["id"] == "abg_all":
        limits = ["None", "All readings", "None"]
    elif referral:
        lo, hi = referral
        band = str(lo) if lo == hi else f"{lo}–{hi}"
        limits = [f"<{lo} mmHg", f"{band} mmHg", f">{hi} mmHg"]
    else:
        last_negative = next((hi for call, _, hi in runs if call == "negative"), 19)
        limits = [f"≤{last_negative} mmHg", "None", f"≥{last_negative + 1} mmHg"]
    expect(page.locator("#policy-regions .policy-key")).to_have_text(
        [
            f"{action} · {bound}"
            for action, bound in zip(
                ("Negative call", "Obtain ABG", "Positive call"), limits, strict=True
            )
        ]
    )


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
    assert_policy_legend(page, row)
    tail_note = page.locator("#policy-strip-figure .policy-overflow")
    if row["id"] == "abg_all":
        expect(tail_note).to_contain_text(re.compile(r"all displays.*?ABG", re.I))
    else:
        expect(tail_note).to_contain_text(
            re.compile(r"below 20.*?negative.*?above 100.*?positive", re.I)
        )
    for (call, x1, x2), (expected, first, last) in zip(regions, runs, strict=True):
        assert call == expected
        assert [x1, x2] == pytest.approx([(first - 20) * 10, (last - 19) * 10], abs=1e-5)


def assert_outcomes(page, row):
    outcomes = page.locator(OUTCOMES)
    expect(outcomes.locator("[data-metric]")).to_have_count(8)
    expect(outcomes).to_have_attribute("aria-live", "polite")
    expect(page.locator("#policy-interval-note")).to_have_text(
        "Parentheses give 95% credible intervals."
    )
    referral = next(((lo, hi) for call, lo, hi in region_runs(row) if call == "refer"), None)
    if row["id"] == "abg_all":
        opening = "This policy obtains a confirmatory ABG for every usable TcCO₂ reading."
    elif referral:
        low, high = referral
        bounds = str(low) if low == high else f"{low}–{high}"
        opening = (
            f"This policy obtains a confirmatory ABG when TcCO₂ is {bounds} mmHg. "
            "It classifies lower readings as negative and higher readings as positive."
        )
    else:
        largest_negative = row["negative"][1] if row["negative"] else 19
        opening = (
            "This policy classifies every usable TcCO₂ reading without a confirmatory ABG. "
            f"It classifies readings of {largest_negative} mmHg or lower as negative and "
            f"readings of {largest_negative + 1} mmHg or higher as positive."
        )
    expect(outcomes.locator("p").first).to_have_text(re.compile("^" + re.escape(opening)))
    expect(outcomes).to_contain_text("100 patient-weighted testing occasions")
    for metric, (low, median, high) in row["outcomes"].items():
        statement = page.locator(OUTCOMES + f' [data-metric="{metric}"]')
        expect(statement).to_contain_text(METRIC_LABELS[metric])
        value = statement.locator("strong")
        expect(value).to_be_visible()
        if low is not None and high is not None:
            expect(value).to_have_text(f"{median} ({low}–{high})")
        else:
            numbers = re.findall(r"\d+(?:\.\d+)?", value.inner_text())
            assert numbers == [v for v in (median, low, high) if v is not None]
            expect(value).to_contain_text("unavailable")


def assert_tail_totals(page, group, row):
    histogram = page.locator(HIST)
    tails = histogram.locator("g#policy-tail-totals")
    for side, index, display, selective_decision in [
        ("below", 0, "Below 20 mmHg", "Negative call"),
        ("above", -1, "Above 100 mmHg", "Positive call"),
    ]:
        item = tails.locator(f'[data-tail="{side}"]')
        decision = "Obtain ABG" if row["id"] == "abg_all" else selective_decision
        frequency = f"{group['total'][index] / 100:.2f} per 100"
        expect(item.locator("text")).to_have_text([display, frequency, decision])
        spoken = f"{display}, {frequency}, {decision}."
        expect(item).to_have_accessible_name(spoken)
        expect(histogram).to_have_accessible_description(re.compile(re.escape(spoken)))


def assert_tail_positions(page):
    svg = page.locator(HIST)
    box = svg.bounding_box()
    top = min(line.bounding_box()["y"] for line in svg.locator(".policy-histogram-grid").all())
    labels = []
    for side in ("below", "above"):
        lines = svg.locator(f'#policy-tail-totals [data-tail="{side}"] text')
        expect(lines).to_have_count(3)
        bounds = lines.evaluate_all("""items => items.map(node => {
            const box = node.getBoundingClientRect();
            return {x: box.x, y: box.y, right: box.right, bottom: box.bottom,
                    font: parseFloat(getComputedStyle(node).fontSize)};
        })""")
        assert all(
            line["font"] >= 12
            and box["x"] <= line["x"]
            and line["right"] <= box["x"] + box["width"] + 0.5
            for line in bounds
        )
        assert box["y"] <= bounds[0]["y"] and bounds[-1]["bottom"] + 3 <= top
        assert all(a["bottom"] <= b["y"] + 0.5 for a, b in zip(bounds, bounds[1:]))
        labels.append((min(line["x"] for line in bounds), max(line["right"] for line in bounds)))
    left, right = labels
    assert left[0] - box["x"] < 12 and box["x"] + box["width"] - right[1] < 12
    assert left[1] + 8 < right[0]


def test_pooled_policy_works_while_the_histogram_is_pending(page, policy_url):
    doc = mock_policy(page, histogram=True)
    held = []
    page.route("**/assets/data/" + HISTOGRAM, lambda route: held.append(route))
    with page.expect_request("**/assets/data/" + HISTOGRAM):
        page.goto(policy_url, wait_until="domcontentloaded")

    expect(page.locator(STRIP)).to_be_visible()
    policy_choice(page, "fixed_40_50").check()
    assert_outcomes(page, synthetic_policy()["policies"][-2])
    page.select_option("#explainer-setting", "icu")
    expect(page.locator("#policy-view")).to_be_hidden()
    expect(page.locator("#policy-status")).to_contain_text(
        "Loading policy results for Critical Care Billing"
    )
    page.fill("#explainer-reading", "65")

    held[0].fulfill(content_type="application/json", body=json.dumps(doc, separators=(",", ":")))
    expect(page.locator(HIST)).to_be_visible()
    expect(page.locator("#policy-setting")).to_have_text("Critical Care Billing")
    expect(policy_choice(page, "fixed_40_50")).to_be_checked()
    group = doc["groups"]["icu"]
    assert_histogram(page, group, group["policies"][-2], 65)
    assert_outcomes(page, group["policies"][-2])


def assert_bin_table(table, group, row):
    expect(table.get_by_role("columnheader")).to_have_text(
        ["TcCO₂ (mmHg)", "Total", "Policy decision", "Wrong calls"]
    )
    expect(table.get_by_role("rowheader")).to_have_count(83)
    actual = table.get_by_role("row").evaluate_all(
        "rows => rows.slice(1).map(row => Array.from(row.cells, cell => cell.textContent))"
    )
    expected = []
    for i, total in enumerate(group["total"]):
        display = i + 19
        label = "Below 20" if display == 19 else "Above 100" if display == 101 else str(display)
        if (i == 0 and row["id"] != "abg_all") or (
            row["negative"] and row["negative"][0] <= display <= row["negative"][1]
        ):
            decision, errors = "Negative call", group["missed"][i]
        elif (i == 82 and row["id"] != "abg_all") or (
            row["positive"] and row["positive"][0] <= display <= row["positive"][1]
        ):
            decision, errors = "Positive call", group["falsePositive"][i]
        else:
            decision, errors = "Obtain ABG", 0
        expected.append([label, f"{total / 100:.2f}", decision, f"{errors / 100:.2f}"])
    assert actual == expected


@pytest.mark.parametrize(("width", "mobile"), [(1280, False), (375, True)])
def test_histogram_shares_reading_and_setting_but_keeps_policy_independent(
    new_context, policy_url, width, mobile
):
    with new_context(
        viewport={"width": width, "height": 820}, is_mobile=mobile, has_touch=mobile
    ) as ctx:
        page = ctx.new_page()
        doc = mock_policy(page, histogram=True)
        requested = []
        page.on("request", lambda request: requested.append((request.method, request.url)))
        page.goto(policy_url, wait_until="domcontentloaded")
        expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        baseline = policy_choice(page, "cap_5")
        expect(baseline).to_be_checked()
        expect(page.locator(HIST)).to_be_visible()
        expect(page.locator("#overview-risk-caption")).to_contain_text("exact TcCO₂ reading")
        expect(page.locator("#policy-histogram-caption")).to_contain_text(
            "corner labels pool readings below 20 and above 100 mmHg"
        )
        expect(page.locator(STRIP)).to_be_hidden()
        bars = page.locator(HIST + " rect[data-bin]")
        expect(bars).to_have_count(81)
        expect(page.locator("#policy-tail-totals [data-tail]")).to_have_count(2)
        histogram_figure = page.locator("#policy-histogram-figure").bounding_box()
        outcomes_figure = page.locator("#policy-histogram-figure + #policy-outcomes").bounding_box()
        assert_tail_positions(page)
        assert histogram_figure["y"] + histogram_figure["height"] <= outcomes_figure["y"] + 1
        assert_histogram(page, doc["groups"]["all"], synthetic_policy()["policies"][2], 47)
        pooled_heights = bars.evaluate_all("bars => bars.map(bar => bar.getAttribute('height'))")
        assert_histogram_alignment(page)

        disclosure = page.get_by_text("Values by TcCO₂ display", exact=True)
        expect(disclosure).to_be_visible()
        if mobile:
            disclosure.tap()
        else:
            disclosure.focus()
            page.keyboard.press("Enter")
        table = page.get_by_role("table", name=re.compile("Posterior means per 100"))
        assert_bin_table(table, doc["groups"]["all"], synthetic_policy()["policies"][2])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        before = list(requested)
        assert len([url for _, url in before if url.endswith(HISTOGRAM)]) == 1
        ctx.set_offline(True)
        baseline.focus()
        page.keyboard.press("ArrowRight")
        expect(policy_choice(page, "cap_10")).to_be_checked()
        final = policy_choice(page, "fixed_35_55")
        if mobile:
            final.tap()
        else:
            final.check()
        expect(final).to_be_checked()
        assert_histogram(page, doc["groups"]["all"], synthetic_policy()["policies"][-1], 47)
        policy_choice(page, "abg_all").check()
        expect(page.locator(HIST + " rect[data-error]")).to_have_count(0)
        assert_histogram(page, doc["groups"]["all"], synthetic_policy()["policies"][0], 47)
        assert_bin_table(table, doc["groups"]["all"], synthetic_policy()["policies"][0])
        assert (
            bars.evaluate_all("bars => bars.map(bar => bar.getAttribute('height'))")
            == pooled_heights
        )
        baseline.check()

        page.fill("#explainer-reading", "65")
        for key, label in [
            ("icu", "Critical Care Billing"),
            ("ed_inp", "ED/noncritical inpatient"),
            ("pft", "Ambulatory"),
        ]:
            page.select_option("#explainer-setting", key)
            expect(page.locator("#policy-setting")).to_have_text(label)
            row = doc["groups"][key]["policies"][2]
            assert_histogram(page, doc["groups"][key], row, 65)
            assert_bin_table(table, doc["groups"][key], row)
            assert_outcomes(page, row)
            expect(policy_range_label(page, row["id"])).to_have_text(
                f"ABG at {row['negative'][1] + 1}–{row['positive'][0] - 1} mmHg"
            )
            expect(baseline).to_be_checked()
            assert_histogram_alignment(page)
        page.locator("#explainer-tails").get_by_role("button", name="Highlight ≥52 mmHg").click()
        expect(page.locator("#reflex-abg")).to_contain_text("PaCO₂ ≥45 mmHg")
        assert_histogram(page, doc["groups"]["pft"], doc["groups"]["pft"]["policies"][2], 65)
        page.fill("#explainer-reading", "65.5")
        expect(page.locator(HIST)).to_be_visible()
        expect(page.locator(HIST + " [data-selected-reading]")).to_have_count(0)
        page.click("#explainer-reset")
        expect(page.locator("#policy-setting")).to_have_text("All settings")
        assert_histogram(page, doc["groups"]["all"], synthetic_policy()["policies"][2], 47)
        assert requested == before
        assert not urlsplit(page.url).query
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.evaluate("!localStorage.length && !sessionStorage.length")


def assert_histogram(page, group, policy, reading):
    assert_policy_legend(page, policy)
    histogram = page.locator(HIST)
    geometry = histogram.evaluate("""svg => {
        const ticks = [...svg.querySelectorAll('.policy-histogram-grid')].map(line => {
            const label = line.nextElementSibling, bounds = label.getBoundingClientRect();
            const y = new DOMPoint(line.x1.baseVal.value, line.y1.baseVal.value)
                .matrixTransform(line.getScreenCTM()).y;
            return [Number(label.textContent), y, bounds.top, bounds.bottom];
        });
        const marks = (selector, bin, kind) => [...svg.querySelectorAll(selector)].map(rect => {
            const {top, bottom} = rect.getBoundingClientRect();
            return [Number(rect.dataset[bin]), rect.dataset[kind], top, bottom];
        });
        const marker = svg.querySelector('[data-selected-reading]');
        const bin = svg.querySelector('rect[data-bin="' + marker.dataset.selectedReading + '"]');
        const bounds = bin.getBoundingClientRect(), center = bounds.left + bounds.width / 2;
        const markerX = new DOMPoint(marker.x1.baseVal.value, marker.y1.baseVal.value)
            .matrixTransform(marker.getScreenCTM()).x;
        return {ticks, markerOffset: markerX - center, bars: marks('rect[data-bin]', 'bin', 'call'),
                errors: marks('rect[data-error]', 'display', 'error')};
    }""")
    assert abs(geometry["markerOffset"]) < 0.6
    ticks = geometry["ticks"]
    assert len(ticks) >= 2 and ticks[0][0] == 0
    assert all(top <= y <= bottom for _, y, top, bottom in ticks)
    baseline, top_tick, top_y = ticks[0][1], ticks[-1][0], ticks[-1][1]
    assert baseline > top_y and top_tick > 0
    pixels_per_occasion = (baseline - top_y) / top_tick
    for value, y, _, _ in ticks:
        assert y == pytest.approx(baseline - value * pixels_per_occasion, abs=0.12)

    def check_marks(marks, expected):
        assert [(display, kind) for display, kind, _, _ in marks] == [
            (display, kind) for display, kind, _ in expected
        ]
        for (_, _, top, bottom), (_, _, hundredths) in zip(marks, expected, strict=True):
            assert bottom == pytest.approx(baseline, abs=0.12)
            assert top == pytest.approx(baseline - hundredths / 100 * pixels_per_occasion, abs=0.12)

    calls = [call for call, first, last in region_runs(policy) for _ in range(first, last + 1)]
    check_marks(
        geometry["bars"], list(zip(range(20, 101), calls, group["total"][1:-1], strict=True))
    )
    assert_tail_totals(page, group, policy)
    expected = []
    for display, call in enumerate(calls, start=20):
        if call != "refer":
            name = "missed" if call == "negative" else "falsePositive"
            if mass := group[name][display - 19]:
                expected.append((display, name, mass))
    check_marks(geometry["errors"], expected)
    expect(histogram.locator("[data-selected-reading]")).to_have_attribute(
        "data-selected-reading", str(reading)
    )


def assert_histogram_alignment(page):
    deviations = page.evaluate(
        """() => {
          const overview = document.querySelector('#explainer-overview svg[data-panel="probability"]');
          const hist = document.querySelector('#policy-histogram');
          return [...overview.querySelectorAll('.overview-x-tick')].map(tick => {
            const bin = hist.querySelector(`rect[data-bin="${tick.textContent}"]`);
            const p = new DOMPoint(tick.x.baseVal.getItem(0).value, 0).matrixTransform(tick.getScreenCTM());
            const q = new DOMPoint(bin.x.baseVal.value + bin.width.baseVal.value / 2, 0)
              .matrixTransform(bin.getScreenCTM());
            return Math.abs(p.x - q.x);
          });
        }"""
    )
    assert len(deviations) == 5
    assert max(deviations) < 0.6


def test_selective_full_grid_band_still_classifies_both_tails(page, policy_url):
    pooled = synthetic_policy()
    row = pooled["policies"][1]
    row["negative"] = row["positive"] = None
    ordinary, singleton, empty = pooled["policies"][2:5]
    ordinary["negative"], ordinary["positive"] = [20, 39], [58, 100]
    singleton["negative"], singleton["positive"] = [20, 49], [51, 100]
    empty["negative"], empty["positive"] = [20, 49], [50, 100]
    doc = mock_policy(page, document=pooled, histogram=True)
    page.goto(policy_url, wait_until="domcontentloaded")
    policy_choice(page, row["id"]).check()
    expect(policy_range_label(page, row["id"])).to_have_text("ABG at 20–100 mmHg")
    expect(page.locator(HIST + ' rect[data-call="refer"]')).to_have_count(81)
    expect(page.locator(OUTCOMES)).to_contain_text("when TcCO₂ is 20–100 mmHg")
    group = doc["groups"]["all"]
    assert_tail_totals(page, group, row)
    ordinary_peak = max(max(g["total"][1:-1]) for g in doc["groups"].values())
    axis = page.locator(HIST + " .policy-histogram-grid + text")
    assert float(axis.last.text_content()) == math.ceil(ordinary_peak / 100)
    page.get_by_text("Values by TcCO₂ display", exact=True).click()
    table = page.get_by_role("table", name=re.compile("Posterior means per 100"))
    assert_bin_table(table, group, row)
    policy_choice(page, "abg_all").check()
    assert_tail_totals(page, group, pooled["policies"][0])
    assert_bin_table(table, group, pooled["policies"][0])
    assert_outcomes(page, pooled["policies"][0])
    for strategy in (row, ordinary, singleton, empty, pooled["policies"][0]):
        policy_choice(page, strategy["id"]).check()
        assert_histogram(page, group, strategy, 47)


def test_histogram_detects_an_incorrect_vertical_scale(page, policy_url):
    doc = mock_policy(page, histogram=True)
    page.goto(policy_url, wait_until="domcontentloaded")
    expect(page.locator(HIST + " rect[data-bin]")).to_have_count(81)
    group, row = doc["groups"]["all"], synthetic_policy()["policies"][2]
    assert_histogram(page, group, row, 47)
    # Double the heights of every total and error portion, leaving the labeled axis in place.
    page.locator(HIST + " rect").evaluate_all("""bars => {
        for (const bar of bars) {
            const height = Number(bar.getAttribute("height"));
            bar.setAttribute("y", Number(bar.getAttribute("y")) - height);
            bar.setAttribute("height", 2 * height);
        }
    }""")
    with pytest.raises(AssertionError):
        assert_histogram(page, group, row, 47)


@pytest.mark.parametrize(
    "failure", ["checksum", "denominator", "error outside calls", "pooled revision"]
)
def test_histogram_validation_keeps_verified_pooled_fallback(page, policy_url, failure):
    def damage(document):
        if failure == "denominator":
            document["groups"]["icu"]["total"][0] = 500
        elif failure == "error outside calls":
            document["groups"]["all"]["missed"][-1] = 0
        elif failure == "pooled revision":
            document["pooled_policy_sha256"] = "f" * 64

    mock_policy(
        page,
        histogram=True,
        histogram_transform=damage,
        histogram_response=b"{}" if failure == "checksum" else None,
    )
    page.goto(policy_url, wait_until="domcontentloaded")
    expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
    expect(page.locator("#policy-status")).to_contain_text("are unavailable")
    expect(page.locator(STRIP)).to_be_visible()
    expect(page.locator(HIST)).to_be_hidden()
    expect(page.locator("#policy-setting")).to_have_text("All settings")
    page.select_option("#explainer-setting", "icu")
    expect(page.locator("#policy-view")).to_be_hidden()
    expect(page.locator("#policy-status")).to_contain_text("Critical Care Billing")
    expect(page.locator("#policy-status")).to_contain_text("All settings")


@pytest.mark.parametrize(
    ("failure", "status"), [("incorrect hash", 200), ("missing file", 404), ("invalid schema", 200)]
)
def test_bad_policy_keeps_prediction(page, policy_url, failure, status):
    document = synthetic_policy()
    if failure == "invalid schema":
        document["policies"][1]["id"] = "abg_all"
    payload = b"{}" if failure == "incorrect hash" else None
    mock_policy(page, document=document, response_bytes=payload, status=status)
    page.goto(policy_url, wait_until="domcontentloaded")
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
    page.goto(policy_url, wait_until="domcontentloaded")
    expect(page.locator("#explainer-status")).to_contain_text(re.compile("verif|unavailable", re.I))
    expect(policy_range_label(page, row["id"])).to_have_text("ABG at 20–99 mmHg")
    expect(policy_range_label(page, singleton["id"])).to_have_text("ABG at 50 mmHg")
    expect(policy_range_label(page, empty["id"])).to_have_text("No displays referred")
    for strategy in (singleton, empty):
        policy_choice(page, strategy["id"]).check()
        assert_strip(page, strategy)
        assert_outcomes(page, strategy)
    policy_choice(page, row["id"]).check()
    assert_strip(page, row)
    assert_outcomes(page, row)
    for metric in ("misses", "falsePositives"):
        value = page.locator(OUTCOMES + f' [data-metric="{metric}"] strong')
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
        page.goto(policy_url, wait_until="domcontentloaded")
        if javascript:
            expect(page.locator("#explainer-distribution .posterior-line")).to_be_visible()
        expect(page.locator("#policy-view")).to_be_hidden()
        expect(page.locator("#reflex-abg a[href*='referral-tables']")).to_be_visible()
        assert not any(url.endswith(ASSET) for url in requested)


def test_wrong_graphics_fail_even_with_correct_numbers(page, policy_url):
    doc = synthetic_policy()
    mock_policy(page, document=doc)
    page.goto(policy_url, wait_until="domcontentloaded")
    row = next(r for r in doc["policies"] if r["id"] == "fixed_40_50")
    policy_choice(page, row["id"]).check()
    assert_strip(page, row)
    assert_outcomes(page, row)
    mark = page.locator(STRIP + " rect[data-call=refer]")
    mark.evaluate("n => n.setAttribute('transform','translate(10)')")
    with pytest.raises(AssertionError):
        assert_strip(page, row)
