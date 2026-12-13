"""Check the manuscript companion's numbers and the geometry actually drawn by the browser."""

import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from playwright.sync_api import expect

from scripts.stage_web_python import stage_web_python
from scripts.visual_qa import _serve_web
from tcco2_accuracy.core.conditional_reporting import display_range

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "models/pages"
DISTRIBUTION = "#explainer-distribution"
OVERVIEW = "#explainer-overview"
EVIDENCE = ROOT / ".pytest_tmp/e2e/research-explainer"


@pytest.fixture(scope="module")
def companion_url():
    stage_web_python(ROOT)
    with _serve_web() as url:
        yield url + "/"


@pytest.fixture(scope="module")
def lookup():
    return json.loads((PAGES / "conditional-lookup.json").read_bytes())["groups"]


@pytest.fixture(scope="module")
def plots():
    return json.loads((PAGES / "prediction-plots.json").read_bytes())["groups"]


def select_tail(page, cutoff):
    page.locator("#explainer-tails").get_by_role("button", name=re.compile(f"≥{cutoff}")).click()


def observed_points(svg):
    # Calibrate with the visible tick labels and grid lines. Apply the browser's final
    # transformation separately to every element; reading path.d alone misses CSS/SVG flips.
    return svg.evaluate(r"""svg => {
      const screen = (node, x, y) => {
        const pt = new DOMPoint(x, y).matrixTransform(node.getScreenCTM());
        return [pt.x, pt.y];
      };
      const one = sel => svg.querySelector(sel);
      const all = sel => [...svg.querySelectorAll(sel)];
      const panel = svg.dataset.panel;
      const labels = all("text").filter(n => /^-?\d+(\.\d+)?%?$/.test(n.textContent.trim()));
      const anchor = n => screen(n, n.x.baseVal[0].value, n.y.baseVal[0].value);
      const xlabels = panel ? all(".overview-x-tick") :
        labels.filter(n => n.y.baseVal[0].value === svg.viewBox.baseVal.height - 30);
      const ylabels = panel ? all(".overview-y-tick") :
        labels.filter(n => n.getAttribute("text-anchor") === "end").slice(0,3);
      const lines = all("line").filter(n =>
        Number(n.getAttribute("x2")) - Number(n.getAttribute("x1")) > 20 &&
        Number(n.getAttribute("y2")) === Number(n.getAttribute("y1")));
      const gridYs = lines.map(n => screen(n,n.x1.baseVal.value,n.y1.baseVal.value)[1]);
      const xt = xlabels.map(n => [parseFloat(n.textContent),anchor(n)[0]]);
      const yTicks = labels => labels.map(n => {
        const y = anchor(n)[1];
        const closest = gridYs.reduce((a,b) => Math.abs(a-y) < Math.abs(b-y) ? a : b, Infinity);
        if (Math.abs(closest-y) > 7) throw Error("Cannot locate the labeled horizontal grid line");
        return [parseFloat(n.textContent),closest];
      });
      const yt = yTicks(ylabels);
      function unscale(point, ticks) {
        if (ticks.length < 2) throw Error("Cannot calibrate the visible axis");
        const [a,b] = ticks[0], [c,d] = ticks[ticks.length-1];
        if (ticks === xt ? (d-b)/(c-a) <= 0 : (d-b)/(c-a) >= 0)
          throw Error("Visible axis runs in the wrong direction");
        return a + (point-b)*(c-a)/(d-b);
      }
      function data(n,x,y) {
        const [sx,sy] = screen(n,x,y);
        return [unscale(sx,xt),unscale(sy,yt)];
      }
      function vertices(selector) {
        const n = one(selector);
        if (!n) return [];
        const d = n.getAttribute("d") || "";
        if (/[^MLZmlz\d\s.,+e-]/.test(d) || /[ml]/.test(d))
          throw Error("Expected a line segment connecting released samples");
        const v = d.match(/[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?/gi).map(Number);
        return v.filter((_,i) => !(i%2)).map((x,i) => data(n,x,v[2*i+1]));
      }
      function marker(selector) {
        const n = one(selector);
        return n ? data(n, Number(n.getAttribute("x1")),Number(n.getAttribute("y1")))[0] : null;
      }
      if (panel) {
        const reference = one(".overview-reference-density");
        const axis = one(".overview-reference-axis");
        const bounds = axis ? [axis.x1.baseVal.value, axis.x2.baseVal.value].map(x => unscale(
          screen(axis, x, axis.y1.baseVal.value)[0], xt)) : null;
        return {cursor:marker(".overview-cursor"), median:vertices(".overview-median"),
          band:vertices(".overview-band"), p45:vertices(".overview-tail-45"),
          p52:vertices(".overview-tail-52"), reference: reference ? vertices(".overview-reference-density") : [],
          referenceBounds: bounds};
      }
      const distribution = {xticks:xt, yticks:yt, prior:vertices(".prior-line"), posterior:vertices(".posterior-line"),
        tail:vertices(".tail-area"), median:marker(".median-marker"), cutoff:marker(".cut-marker"),
        limits:all(".interval-marker").map(n => data(n,n.x1.baseVal.value,n.y1.baseVal.value)[0])};
      distribution.likelihood = vertices(".likelihood-line");
      return distribution;
    }""")


def pressure_domain(svg):
    points = observed_points(svg)["posterior"]
    return [points[0][0], points[-1][0]]


def assert_transient_selection(page, original_url):
    assert page.url == original_url
    assert page.evaluate("() => [localStorage.length, sessionStorage.length]") == [0, 0]


def assert_density_geometry(svg, group, row, display, cutoff, reading=47):
    drawn = observed_points(svg)
    assert drawn["limits"] == pytest.approx([row["interval"][0], row["interval"][2]], abs=0.02)
    assert drawn["median"] == pytest.approx(row["interval"][1], abs=0.02)
    assert drawn["cutoff"] == pytest.approx(cutoff, abs=0.02)
    grid = np.arange(4001) / 16
    for which, values in [("prior", group["prior_density"]), ("posterior", display["density"])]:
        x, y = np.array(drawn[which]).T
        # The full view draws every approved sample. Separate the 0.01-pixel path
        # rounding on each axis, so a steep density near the median stays testable on mobile.
        np.testing.assert_allclose(x, grid, atol=0.01, rtol=0)
        np.testing.assert_allclose(y, np.asarray(values) / 100000, atol=0.00003, rtol=0)
    assert_likelihood_geometry(drawn, group, reading)
    x, y = np.array(drawn["tail"]).T
    # The shaded boundary follows the released drawing vertices and closes at zero.
    # The separately released threshold probability is checked through its numerical readout.
    selected = grid >= cutoff
    np.testing.assert_allclose(x[:-2], grid[selected], atol=0.01, rtol=0)
    np.testing.assert_allclose(
        y[:-2], np.asarray(display["density"])[selected] / 100000, atol=0.00003, rtol=0
    )
    np.testing.assert_allclose(x[-2:], [grid[-1], cutoff], atol=0.01, rtol=0)
    np.testing.assert_allclose(y[-2:], [0, 0], atol=0.00003, rtol=0)


def assert_likelihood_geometry(drawn, group, reading):
    x, density = np.array(drawn["likelihood"]).T
    offset = group["offset_start"] + np.arange(len(group["relative"])) / 4
    area = np.trapezoid(group["relative"], offset)
    shifted = x - reading
    # The path uses released quarter-mmHg nodes, with interpolated view endpoints.
    # Check the positions before removing the 0.01-pixel serialization error.
    nodes = offset[0] + np.round(4 * (shifted[1:-1] - offset[0])) / 4
    np.testing.assert_allclose(shifted[1:-1], nodes, atol=0.012, rtol=0)
    expected = np.interp(np.r_[shifted[0], nodes, shifted[-1]], offset, group["relative"]) / area
    np.testing.assert_allclose(density, expected, atol=0.00004, rtol=0)


def assert_summary(page, row):
    lower, median, upper = [display_range(p) for p in row["report"]["quantiles"]]
    expect(page.locator("#explainer-median")).to_have_text(f"{median} mmHg")
    expect(page.locator("#explainer-interval")).to_have_text(f"{lower} to {upper} mmHg")
    for cutoff, p in zip((45, 52), row["report"]["probabilities"], strict=True):
        button = page.locator("#explainer-tails").get_by_role(
            "button", name=re.compile(f"≥{cutoff}")
        )
        expect(button.locator(".tail-value")).to_have_text(display_range(p, percent=True))


def assert_overview(page, rows, reading, group, prior_peak):
    report = rows[reading - 20]["report"]
    lower, median, upper = map(display_range, report["quantiles"])
    p45, p52 = [display_range(p, percent=True) for p in report["probabilities"]]
    summary = page.locator("strong#overview-selection")
    expect(summary).to_have_text(
        f"At TcCO₂ {reading} mmHg, median PaCO₂ is {median} mmHg "
        f"(95% prediction interval {lower} to {upper} mmHg). "
        f"The probabilities of reaching 45 and 52 mmHg are {p45} and {p52}, respectively."
    )
    expect(summary).to_have_css("font-weight", "700")
    pressure = observed_points(page.locator(OVERVIEW + " svg[data-panel=pressure]"))
    risk = observed_points(page.locator(OVERVIEW + " svg[data-panel=probability]"))
    for panel in [pressure, risk]:
        assert panel["cursor"] == pytest.approx(reading, abs=0.05)
    reference_x, reference_pressure = np.array(pressure["reference"]).T
    reference_left, reference_right = pressure["referenceBounds"]
    reference_grid = np.arange(1921) / 16
    np.testing.assert_allclose(reference_pressure, reference_grid, atol=0.012, rtol=0)
    np.testing.assert_allclose(
        (reference_x - reference_left) / (reference_right - reference_left),
        np.asarray(group["prior_density"])[: len(reference_grid)] / prior_peak,
        atol=0.001,
        rtol=0,
    )
    grid = np.arange(20, 101)
    for vertices, expected in [
        (pressure["median"], [r["interval"][1] for r in rows]),
        (risk["p45"], [100 * r["tails"][0] for r in rows]),
        (risk["p52"], [100 * r["tails"][1] for r in rows]),
    ]:
        x, y = np.array(vertices).T
        np.testing.assert_allclose(x, grid, atol=0.04, rtol=0)
        np.testing.assert_allclose(y, expected, atol=0.08, rtol=0)
    band = np.asarray(pressure["band"])
    for t, row in zip(grid, rows, strict=True):
        y = band[np.isclose(band[:, 0], t, atol=0.04), 1]
        np.testing.assert_allclose(
            [y.min(), y.max()], np.asarray(row["interval"])[[0, 2]], atol=0.08
        )


def assert_companion_layout(page, width):
    available = page.evaluate("document.documentElement.clientWidth")
    content_width = min(1280, available * 0.92)
    for selector in [
        ".research-mast",
        ".research-page",
        ".story-intro p",
        "#reflex-abg > p:first-of-type",
    ]:
        assert page.locator(selector).bounding_box()["width"] == pytest.approx(content_width, abs=1)
    table = page.get_by_role("table", name="Agreement studies by reference population")
    expect(table).to_be_visible()
    expect(table.get_by_role("columnheader")).to_have_text(
        ["Reference population", "Agreement evidence used for prediction"]
    )
    expect(table.locator("thead")).to_have_css("clip-path", "none")
    with (ROOT / "models/future_setting/source_ledger.csv").open() as source:
        studies = list(csv.DictReader(source))
    assignments = [
        ("All settings", "Overall agreement model", "main"),
        ("Critical Care Billing", "Intensive care studies", "icu"),
        ("ED/noncritical inpatient", "Acute respiratory failure studies", "arf"),
        ("Ambulatory", "Lung function studies", "lft"),
    ]
    for population, label, fit in assignments:
        publications = {r["publication_id"] for r in studies if fit in r["strata"].split("|")}
        row = table.get_by_role("row").filter(
            has=page.get_by_role("rowheader", name=population, exact=True)
        )
        expect(row.get_by_role("cell")).to_have_text(f"{label}, {len(publications)} publications")
    expect(page.get_by_role("link", name="View the study list")).to_have_attribute(
        "href", re.compile(r"/works-in-progress/study-appraisal\.csv$")
    )
    table_box = table.bounding_box()
    prose = page.locator(".methods-layout > div").first.bounding_box()
    if width > 760:
        assert table_box["x"] > prose["x"] + prose["width"]
        heading = page.locator(".overview-heading").bounding_box()
        population = page.locator("#overview-setting").bounding_box()
        assert population["x"] + population["width"] == pytest.approx(
            heading["x"] + heading["width"], abs=1
        )
    else:
        assert table_box["y"] > prose["y"] + prose["height"]


@pytest.mark.parametrize("width", [1440, 375])
def test_companion_linked_readings(new_context, companion_url, lookup, plots, width):
    context = new_context(
        viewport={"width": width, "height": 850}, has_touch=width == 375, is_mobile=width == 375
    )
    page = context.new_page()
    traffic = []
    page.on("request", lambda r: traffic.append((r.method, r.url)))
    page.add_init_script(
        """document.addEventListener('research-selection', e => window.lastReading = e.detail)"""
    )
    page.goto(companion_url, wait_until="domcontentloaded")
    expect(page.locator(DISTRIBUTION + " .posterior-line")).to_be_visible()
    expect(page.locator("#explainer-reading")).to_have_value("47")
    expect(page.locator("#explainer-setting")).to_have_value("all")
    assert_summary(page, lookup["all"]["rows"][27])
    expect(page.locator("#policy-view")).to_be_visible()
    expected = {"conditional-lookup.json", "prediction-plots.json", "pooled-reflex-abg.json"}
    hashes = json.loads(page.locator("#lookup-hashes").text_content())
    optional = "reflex-abg-histograms.json"
    if optional in hashes:
        expected.add(optional)
        expect(page.locator("#policy-histogram-figure")).to_be_visible()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=EVIDENCE / f"research-{width}.png", full_page=True)
    assert {
        urlsplit(url).path.split("/")[-1] for _, url in traffic if "/assets/data/" in url
    } == expected
    density_svg = page.locator(DISTRIBUTION + " svg")
    opening = observed_points(density_svg)
    expect(density_svg.locator(".likelihood-line")).to_be_visible()
    expect(
        page.locator(DISTRIBUTION).get_by_text("Likelihood (scaled for display)", exact=True)
    ).to_be_visible()
    expect(page.locator(DISTRIBUTION + " figcaption")).to_contain_text("area of 1")
    assert density_svg.locator(".likelihood-line").evaluate(
        "node => getComputedStyle(node).strokeDasharray"
    ) != density_svg.locator(".prior-line").evaluate(
        "node => getComputedStyle(node).strokeDasharray"
    )
    expect(page.locator(".story-intro")).to_contain_text("prior is the distribution of PaCO₂")
    expect(page.locator(".story-intro")).to_contain_text("qualifying TriNetX encounters in 2022")
    expect(page.locator("strong#explainer-interpretation")).to_have_text(
        "With an observed TcCO₂ value of 47 mmHg, the predicted median PaCO₂ is 44 mmHg, "
        "with a 95% prediction interval of 35 to 53 mmHg."
    )
    assert "url(" in density_svg.locator(".tail-area").evaluate(
        "node => getComputedStyle(node).fill"
    )
    before = traffic.copy()
    assert_transient_selection(page, companion_url)
    page.select_option("#explainer-setting", "pft")
    ambulatory = observed_points(density_svg)
    for key in ("xticks", "yticks"):
        all_ticks, pft_ticks = np.array(opening[key]), np.array(ambulatory[key])
        np.testing.assert_array_equal(all_ticks[:, 0], pft_ticks[:, 0])
        np.testing.assert_allclose(np.diff(all_ticks[:, 1]), np.diff(pft_ticks[:, 1]), atol=0.03)
    assert opening["posterior"] != ambulatory["posterior"]
    page.fill("#explainer-reading", "51")
    page.select_option("#explainer-setting", "icu")
    select_tail(page, 52)
    assert_summary(page, lookup["icu"]["rows"][31])
    expect(page.locator("#explainer-interpretation")).to_contain_text(
        "With an observed TcCO₂ value of 51 mmHg"
    )
    assert traffic == before
    assert_transient_selection(page, companion_url)
    page.context.set_offline(True)
    prior_peak = max(max(group["prior_density"]) for group in plots.values())
    for setting, group in lookup.items():
        page.select_option("#explainer-setting", setting)
        for reading in (20, 47, 100):
            page.fill("#explainer-reading", str(reading))
            expect(page.locator("#explainer-slider")).to_have_value(str(reading))
            assert_summary(page, group["rows"][reading - 20])
            assert_overview(page, group["rows"], reading, plots[setting], prior_peak)
            assert page.evaluate("window.lastReading") == {"setting": setting, "reading": reading}
    page.locator("#explainer-slider").focus()
    page.keyboard.press("ArrowLeft")
    expect(page.locator("#explainer-reading")).to_have_value("99")
    assert page.evaluate("window.lastReading") == {"setting": "pft", "reading": 99}
    # Click just above 60 on the upper plot and drag to 40 on the lower plot.
    for panel, reading in [("pressure", 60), ("probability", 40)]:
        graph = page.locator(OVERVIEW + f" svg[data-panel={panel}]")
        graph.scroll_into_view_if_needed()
        position = graph.evaluate(
            """(svg, t) => {
            const ticks = [...svg.querySelectorAll('.overview-x-tick')];
            const coordinate = n => new DOMPoint(n.x.baseVal[0].value, n.y.baseVal[0].value)
                .matrixTransform(n.getScreenCTM()).x;
            const a = ticks[0], b = ticks.at(-1);
            const x = coordinate(a) + (t + 0.2 - Number(a.textContent)) *
                (coordinate(b)-coordinate(a))/(Number(b.textContent)-Number(a.textContent));
            const box = svg.getBoundingClientRect();
            return [x, box.top + box.height*0.5];
        }""",
            reading,
        )
        if width == 375:
            page.touchscreen.tap(*position)
        else:
            page.mouse.move(position[0] - 12, position[1])
            page.mouse.down()
            page.mouse.move(*position, steps=5)
            page.mouse.up()
        expect(page.locator("#explainer-reading")).to_have_value(str(reading))
        assert_summary(page, lookup["pft"]["rows"][reading - 20])
        assert page.evaluate("window.lastReading") == {"setting": "pft", "reading": reading}
        graph.focus()
        page.keyboard.press("ArrowRight")
        expect(page.locator("#explainer-reading")).to_have_value(str(reading + 1))
        assert_summary(page, lookup["pft"]["rows"][reading - 19])
    for invalid in ("", "19", "47.5", "101"):
        page.fill("#explainer-reading", invalid)
        expect(page.locator(DISTRIBUTION + " .posterior-line")).to_have_count(0)
        expect(page.locator("#explainer-status")).not_to_have_text("")
        expect(page.locator(OVERVIEW + " .overview-cursor:visible")).to_have_count(0)
        assert page.evaluate("window.lastReading") == {"setting": "pft", "reading": None}
    page.locator("#explainer-reset").click()
    expect(page.locator("#explainer-reading")).to_have_value("47")
    expect(page.locator("#explainer-setting")).to_have_value("all")
    assert_summary(page, lookup["all"]["rows"][27])
    assert traffic == before
    assert_transient_selection(page, companion_url)
    assert not any(method != "GET" or ".npz" in url or "pyodide" in url for method, url in traffic)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize("width", [1280, 375])
def test_rendered_density_geometry_rejects_misleading_graphs(
    page, companion_url, lookup, plots, width
):
    page.set_viewport_size({"width": width, "height": 850})
    page.goto(companion_url, wait_until="domcontentloaded")
    chart = page.locator(DISTRIBUTION)
    svg = chart.locator("svg")
    expect(chart.locator(".posterior-line")).to_be_visible()
    row = lookup["all"]["rows"][27]
    group = plots["all"]
    display = group["rows"][27]
    focused_domain = pressure_domain(svg)
    chart.get_by_role("button", name="Full range").click()
    for cutoff in (45, 52):
        select_tail(page, cutoff)
        assert_density_geometry(svg, group, row, display, cutoff)
    for selector, transform in [
        (".prior-line", "translate(0,-12)"),
        (".posterior-line", "scale(1,0.7)"),
        (".tail-area", "translate(10,0)"),
        (".median-marker", "translate(12,0)"),
        (".likelihood-line", "scale(-1,1)"),
    ]:
        mark = svg.locator(selector)
        mark.evaluate("(n,t) => n.setAttribute('transform',t)", transform)
        with pytest.raises(AssertionError):
            assert_density_geometry(svg, group, row, display, 52)
        mark.evaluate("n => n.removeAttribute('transform')")
    svg.focus()
    for key in ["Home", "Enter", "ArrowRight", "ArrowRight", "Enter"]:
        page.keyboard.press(key)
    expect(chart.get_by_role("button", name="Reset zoom")).to_be_visible()
    assert_summary(page, row)
    selection = pressure_domain(svg)
    assert_likelihood_geometry(observed_points(svg), group, 47)
    page.select_option("#explainer-setting", "pft")
    assert pressure_domain(svg) == pytest.approx(selection, abs=0.02)
    page.locator("#explainer-reset").click()
    assert pressure_domain(svg) == pytest.approx(focused_domain, abs=0.02)


def test_unavailable_or_unverified_release(page, companion_url, lookup):
    def corrupt(route):
        route.fulfill(json={})

    page.route("**/assets/data/prediction-plots.json", corrupt)
    page.goto(companion_url, wait_until="domcontentloaded")
    expect(page.locator("#explainer-status")).to_contain_text(re.compile("verif|unavailable", re.I))
    assert_summary(page, lookup["all"]["rows"][27])
    expect(page.locator(DISTRIBUTION + " .posterior-line")).to_have_count(0)
    page.route("**/assets/data/conditional-lookup.json", corrupt)
    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#explainer-status")).to_contain_text(re.compile("verif|unavailable", re.I))
    expect(page.locator(DISTRIBUTION + " .posterior-line")).to_have_count(0)
    expect(page.locator(OVERVIEW + " svg:visible")).to_have_count(0)


def test_partial_hold_preserves_other_quantities_and_breaks_series(page, companion_url):
    # The production release qualifies all cells. Exercise a hold through the real loader
    # with temporary in-memory responses and hashes; nothing is staged or written as a public asset.
    document = json.loads((PAGES / "conditional-lookup.json").read_bytes())
    row = document["groups"]["all"]["rows"][27]
    row["report"]["quantiles"][1] = row["interval"][1] = None
    row["report"]["probabilities"][1] = row["tails"][1] = None
    chart = json.loads((PAGES / "prediction-plots.json").read_bytes())
    lookup_bytes = json.dumps(document, separators=(",", ":")).encode()
    chart["lookup_sha256"] = hashlib.sha256(lookup_bytes).hexdigest()
    plot_bytes = json.dumps(chart, separators=(",", ":")).encode()
    html = (ROOT / "web/index.html").read_text()
    for name, payload in [
        ("conditional-lookup.json", lookup_bytes),
        ("prediction-plots.json", plot_bytes),
    ]:
        real_digest = hashlib.sha256((PAGES / name).read_bytes()).hexdigest()
        html = html.replace(real_digest, hashlib.sha256(payload).hexdigest())
    page.route(
        "**/assets/data/conditional-lookup.json",
        lambda route: route.fulfill(body=lookup_bytes, content_type="application/json"),
    )
    page.route(
        "**/assets/data/prediction-plots.json",
        lambda route: route.fulfill(body=plot_bytes, content_type="application/json"),
    )
    page.route(companion_url, lambda route: route.fulfill(body=html, content_type="text/html"))
    page.goto(companion_url, wait_until="domcontentloaded")
    summary = page.locator("#explainer-result")
    expect(summary).to_contain_text(
        re.compile("unresolved|unqualified|withheld|unavailable|precision", re.I)
    )
    expect(summary).to_contain_text(re.compile(r"35\D+53"))
    thresholds = page.locator("#explainer-tails")
    expect(thresholds.get_by_role("button", name=re.compile("≥45"))).to_contain_text("47%")
    expect(thresholds.get_by_role("button", name=re.compile("≥52"))).not_to_contain_text("5%")
    expect(page.locator(DISTRIBUTION + " .median-marker")).to_have_count(0)
    expect(page.locator(DISTRIBUTION + " .interval-marker")).to_have_count(2)
    for selector in [".overview-median", ".overview-tail-52"]:
        paths = page.locator(OVERVIEW + " " + selector)
        moves = sum(
            (d or "").upper().count("M")
            for d in paths.evaluate_all("els => els.map(el => el.getAttribute('d'))")
        )
        assert moves == 2, "A held estimate must interrupt the visible line"
    page.fill("#explainer-reading", "48")
    expect(page.locator(DISTRIBUTION + " .median-dot")).to_be_visible()
    select_tail(page, 52)
    page.fill("#explainer-reading", "47")
    # A familiar threshold can become unresolved when the reading changes.
    held = thresholds.get_by_role("button", name=re.compile("≥52"))
    expect(held).to_contain_text("Unresolved")
    expect(held).to_be_disabled()
    expect(page.locator(DISTRIBUTION + " .tail-area")).to_have_count(0)
    expect(page.locator(DISTRIBUTION + " .posterior-line")).to_be_visible()


def test_companion_loads_while_manuscript_figure_is_pending(page, companion_url):
    pending = []
    allow_image = False
    figure = ROOT / "works-in-progress/paired-prediction.png"

    def serve_figure(route):
        if allow_image:
            route.fulfill(path=figure, content_type="image/png")
        else:
            pending.append(route)

    page.route("**/paired-prediction.png", serve_figure)
    page.goto(companion_url, wait_until="load", timeout=10_000)
    expect(page.locator("#policy-outcomes [data-metric] strong")).to_have_count(8)
    allow_image = True
    for route in pending:
        route.fulfill(path=figure, content_type="image/png")
    image = page.locator('img[src$="/paired-prediction.png"]')
    page.get_by_text("Full manuscript prediction figure and caption", exact=True).click()
    image.scroll_into_view_if_needed()
    assert image.evaluate("img => img.decode().then(() => img.naturalWidth > 0)")


def test_no_script_companion_keeps_both_questions_and_calculator_link(browser, companion_url):
    with browser.new_context(java_script_enabled=False) as context:
        page = context.new_page()
        page.goto(companion_url, wait_until="domcontentloaded")
        expect(page.locator("#reviewed-figure > summary")).to_be_visible()
        expect(
            page.get_by_role("heading", name=re.compile("TcCO₂|PaCO₂|measurement", re.I)).first
        ).to_be_visible()
        expect(
            page.get_by_role("heading", name=re.compile("ABG|blood gas|arterial test", re.I)).first
        ).to_be_visible()
        expect(page.get_by_role("link", name=re.compile("calculator", re.I)).first).to_be_visible()
