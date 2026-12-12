import { verifiedPublicAsset } from "./public-prediction.js";
import { overviewX } from "./reading-overview.js";

const pooledAsset = "pooled-reflex-abg.json";
const histogramAsset = "reflex-abg-histograms.json";
const settings = document.getElementById("explainer-setting");
const histogram = document.getElementById("policy-histogram");
const histogramFigure = document.getElementById("policy-histogram-figure");
const fallbackFigure = document.getElementById("policy-strip-figure");
const settingLabel = document.getElementById("policy-setting");
const view = document.getElementById("policy-view");
const choices = document.getElementById("policy-strategy");
const radios = choices.querySelectorAll("input");
const status = document.getElementById("policy-status");
const metricLabels = {
  referrals: "ABG referrals",
  averted: "ABGs potentially averted",
  misses: "Missed arterial positives",
  falsePositives: "False-positive calls",
};
const callLabels = { negative: "Negative call", refer: "Obtain ABG", positive: "Positive call" };

function checkedPolicies(rows) {
  if (!Array.isArray(rows) || rows.length !== radios.length)
    throw Error("Unsupported policy summary.");
  const policies = new Map();
  for (const [index, radio] of radios.entries()) {
    const row = rows[index];
    if (row.id !== radio.value) throw Error("Missing or out-of-order strategy.");
    for (const side of ["negative", "positive"]) {
      const run = row[side];
      if (run === null) continue;
      if (!Array.isArray(run) || run.length !== 2 || !run.every(Number.isInteger) ||
          run[0] < 20 || run[1] > 100 || run[0] > run[1] ||
          (side === "negative" ? run[0] !== 20 : run[1] !== 100))
        throw Error("Invalid display region.");
    }
    const lastNegative = row.negative?.[1] ?? 19;
    const firstPositive = row.positive?.[0] ?? 101;
    if (lastNegative >= firstPositive ||
        (row.id === "abg_all" && (row.negative || row.positive)) ||
        (row.id === "fixed_40_50" && (lastNegative !== 39 || firstPositive !== 51)) ||
        (row.id === "fixed_35_55" && (lastNegative !== 34 || firstPositive !== 56)))
      throw Error("Incorrect strategy boundaries.");
    for (const metric of Object.keys(metricLabels)) {
      const triple = row.outcomes[metric];
      if (!Array.isArray(triple) || triple.length !== 3) throw Error("Invalid summary.");
      const [lo, median, hi] = triple;
      for (const value of triple) {
        if (value !== null && (typeof value !== "string" || !/^\d+(\.\d+)?$/.test(value) ||
            Number(value) > 100))
          throw Error("Invalid rate per 100.");
      }
      if (median === null || (lo !== null && +lo > +median) || (hi !== null && +hi < +median))
        throw Error("Invalid credible limits.");
    }
    policies.set(radio.value, row);
  }
  return policies;
}

function isCall(row, side, reading) {
  const range = row[side];
  return range && range[0] <= reading && reading <= range[1];
}

function checkedHistograms(doc, pooledHash, pooledPolicies) {
  const populationKeys = [...settings.options].map((option) => option.value);
  if (doc.version !== "reflex_abg_histograms_v1" || doc.pooled_policy_sha256 !== pooledHash ||
      Object.keys(doc).length !== 3 || Object.keys(doc.groups).length !== populationKeys.length)
    throw Error("Unsupported or mismatched histogram release.");
  const results = new Map();
  for (const key of populationKeys) {
    const group = doc.groups[key];
    const policies = key === "all" ? pooledPolicies : checkedPolicies(group.policies);
    if (Object.keys(group).length !== (key === "all" ? 3 : 4) ||
        !["total", "missed", "falsePositive"].every((field) =>
          Array.isArray(group[field]) && group[field].length === 83))
      throw Error("Invalid histogram bins.");
    if (!group.total.every((value) => Number.isInteger(value) && value >= 0 && value <= 10000) ||
        Math.abs(group.total.reduce((sum, value) => sum + value, 0) - 10000) > 41)
      throw Error("Invalid rounded histogram denominator.");
    for (const [field, side] of [["missed", "negative"], ["falsePositive", "positive"]]) {
      for (const [index, value] of group[field].entries()) {
        const released = [...policies.values()].some((row) => isCall(row, side, index + 19));
        if (released ? !Number.isInteger(value) || value < 0 || value > group.total[index] : value !== null)
          throw Error("Invalid histogram error mass.");
      }
    }
    results.set(key, { group, policies });
  }
  return results;
}

function svgElement(name, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

function referralRange(row) {
  const from = (row.negative?.[1] ?? 19) + 1;
  const to = (row.positive?.[0] ?? 101) - 1;
  return from <= to ? [from, to] : null;
}

function displayInterval(range) {
  return range[0] === range[1] ? String(range[0]) : range.join("–");
}

function callRegions(row) {
  return { negative: row.negative, refer: referralRange(row), positive: row.positive };
}

function renderRegions(row, target) {
  const labels = document.getElementById("policy-regions");
  target.before(labels);
  labels.replaceChildren();
  for (const [call, range] of Object.entries(callRegions(row))) {
    const label = document.createElement("span");
    label.className = "policy-key " + call;
    const interval = range ? displayInterval(range) : "none";
    label.textContent = callLabels[call] + " · " + interval;
    labels.append(label);
  }
}

function renderStrip(row) {
  const strip = document.getElementById("policy-strip");
  // Put boundaries halfway between integer displays; 20 and 100 are full cells.
  strip.replaceChildren();
  for (const [call, range] of Object.entries(callRegions(row))) {
    if (!range) continue;
    strip.append(svgElement("rect", {
      "data-call": call, x: (range[0] - 20) * 10, y: 0, width: (range[1] - range[0] + 1) * 10, height: 20,
    }));
  }
}

function renderOutcomes(row) {
  const outcomes = document.getElementById("policy-outcomes");
  outcomes.replaceChildren();
  for (const [metric, label] of Object.entries(metricLabels)) {
    const [lo, median, hi] = row.outcomes[metric];
    const result = document.createElement("div");
    result.dataset.metric = metric;
    const heading = document.createElement("strong");
    heading.textContent = label;
    const plot = svgElement("svg", {"aria-hidden": true});
    plot.append(svgElement("line", {class: "policy-track", x1: "0%", x2: "100%", y1: "50%", y2: "50%"}));
    if (lo !== null && hi !== null)
      plot.append(svgElement("line", {class: "policy-ci", x1: lo + "%", x2: hi + "%", y1: "50%", y2: "50%"}));
    plot.append(svgElement("circle", {cx: median + "%", cy: "50%", r: 4}));
    const value = document.createElement("div");
    value.className = "policy-value";
    const point = document.createElement("b");
    point.textContent = median;
    const limits = document.createElement("span");
    if (lo !== null && hi !== null) limits.textContent = lo + "–" + hi;
    else if (lo === null && hi === null) limits.textContent = "Interval unavailable";
    else limits.textContent = lo === null ? "Lower limit unavailable, upper " + hi : "Lower " + lo + ", upper limit unavailable";
    value.append(point, document.createTextNode(" "), limits);
    result.append(heading, plot, value);
    outcomes.append(result);
  }
  const scale = document.createElement("div");
  scale.className = "policy-outcome-scale";
  scale.setAttribute("aria-hidden", "true");
  const ticks = document.createElement("div");
  for (const tick of ["0", "50", "100"]) {
    const label = document.createElement("span");
    label.textContent = tick;
    ticks.append(label);
  }
  scale.append(ticks);
  outcomes.append(scale);
}

const plotTop = 13;
const plotBottom = 142;

function svgMark(parent, name, attributes, value) {
  const mark = svgElement(name, attributes);
  if (value !== undefined) mark.textContent = value;
  parent.append(mark);
  return mark;
}

function markReading(reading) {
  histogram.querySelector("[data-selected-reading]")?.remove();
  const width = histogram.viewBox.baseVal.width;
  if (!width || !Number.isInteger(reading) || reading < 20 || reading > 100) return;
  const x = overviewX(width, reading);
  svgMark(histogram, "line", {
    "data-selected-reading": reading, x1: x, x2: x, y1: plotTop, y2: plotBottom,
  });
}

function histogramBins(group, row) {
  return group.total.map((mass, index) => {
    const display = index + 19;
    const overflow = display === 19 ? "below" : display === 101 ? "above" : null;
    const label = overflow === "below" ? "Below 20" : overflow === "above" ? "Above 100" : String(display);
    const call = isCall(row, "negative", display) ? "negative"
      : isCall(row, "positive", display) ? "positive" : "refer";
    const error = call === "negative" ? "missed" : call === "positive" ? "falsePositive" : null;
    return { display, label, overflow, call, mass, error, errorMass: error ? group[error][index] : 0 };
  });
}

const per100 = (mass) => (mass / 100).toFixed(2);

function renderBinTable(bins) {
  const rows = bins.map(({ label, mass, call, errorMass }) => {
    const row = document.createElement("tr");
    const header = document.createElement("th");
    header.scope = "row";
    header.textContent = label;
    row.append(header);
    for (const value of [per100(mass), callLabels[call], per100(errorMass)]) {
      row.insertCell().textContent = value;
    }
    return row;
  });
  document.querySelector("#policy-bin-table tbody").replaceChildren(...rows);
}

function renderHistogram(bins, maximum, reading) {
  const width = Math.round(histogram.getBoundingClientRect().width);
  if (width <= 60) return;
  // The two open-ended bins sit apart from the evenly spaced on-grid centers.
  const x = (display) => display === 19 ? overviewX(width, 20) - 11
    : display === 101 ? overviewX(width, 100) + 11 : overviewX(width, display);
  const y = (mass) => plotBottom - mass / maximum * (plotBottom - plotTop);
  const barWidth = (x(21) - x(20)) * 0.9;
  histogram.replaceChildren();
  histogram.setAttribute("viewBox", `0 0 ${width} 204`);
  histogram.setAttribute("height", 204);
  svgMark(histogram, "title", { id: "policy-histogram-title" },
    "Modeled TcCO₂ display histogram for " + settingLabel.textContent);
  const defs = svgMark(histogram, "defs", {});
  for (const [name, stroke] of [["missed", "#202d2d"], ["falsePositive", "#fff"]]) {
    const pattern = svgMark(defs, "pattern", {
      id: "policy-hatch-" + name, patternUnits: "userSpaceOnUse", width: 4, height: 4,
    });
    svgMark(pattern, "path", {
      d: "M-1 1L1 -1M0 4L4 0M3 5L5 3", stroke, "stroke-width": 1,
    });
  }
  const labels = { class: "policy-histogram-axis", "text-anchor": "middle" };
  for (const tick of [0, maximum / 2, maximum]) {
    svgMark(histogram, "line", {
      class: "policy-histogram-grid", x1: x(19) - barWidth / 2, x2: x(101) + barWidth / 2,
      y1: y(tick), y2: y(tick),
    });
    svgMark(histogram, "text", { ...labels, x: x(19) - barWidth / 2 - 5, y: y(tick) + 4,
      "text-anchor": "end" }, tick / 100);
  }
  for (const display of [20, 40, 60, 80, 100]) {
    svgMark(histogram, "text", { ...labels, x: x(display), y: plotBottom + 16 }, display);
  }
  const overflowLabels = { ...labels, class: labels.class + " policy-histogram-overflow-label" };
  svgMark(histogram, "text", { ...overflowLabels, x: x(19), y: plotBottom + 33 }, "<20");
  svgMark(histogram, "text", {
    ...overflowLabels, "text-anchor": "end", x: Math.min(width - 1, x(101) + 10), y: plotBottom + 33,
  }, ">100");
  svgMark(histogram, "text", { ...labels, x: x(60), y: plotBottom + 54 }, "Displayed TcCO₂ (mmHg)");

  for (const { display, label, overflow, call, mass, error, errorMass } of bins) {
    const left = x(display) - barWidth / 2;
    const part = svgMark(histogram, "g", {});
    const bar = svgMark(part, "rect", {
      x: left, y: y(mass), width: barWidth, height: plotBottom - y(mass),
      "data-bin": display, "data-call": call,
      ...(overflow ? { "data-overflow": overflow } : {}),
    });
    const value = label + " mmHg: " + per100(mass) + " per 100. " + callLabels[call] + ".";
    const errors = error ? " " + per100(errorMass) +
      (error === "missed" ? " missed arterial positives." : " false-positive calls.") : "";
    svgMark(bar, "title", {}, value + errors);
    if (errorMass > 0) svgMark(part, "rect", {
      x: left, y: y(errorMass), width: barWidth, height: plotBottom - y(errorMass),
      "data-display": display, "data-error": error, fill: "url(#policy-hatch-" + error + ")",
      "pointer-events": "none",
    });
  }
  markReading(reading);
}

function updateStrategyLabels(policies) {
  for (const radio of radios) {
    const label = radio.closest("label").querySelector(".policy-choice-range");
    if (!label) continue;
    const range = referralRange(policies.get(radio.value));
    label.textContent = range ? "ABG at " + displayInterval(range) + " mmHg" : "ABG outside 20–100 mmHg";
  }
}

async function enableExplorer(pooledHash, histogramHash) {
  status.textContent = "Loading policy summaries…";
  let pooled;
  try {
    const doc = await verifiedPublicAsset(pooledAsset, pooledHash);
    if (doc.version !== "pooled_reflex_abg_v1" || doc.setting !== "all")
      throw Error("Unsupported policy summary.");
    pooled = checkedPolicies(doc.policies);
  } catch {
    status.textContent = "The policy summary could not be verified. The earlier reviewed policy tables are linked below.";
    return;
  }
  let histograms = null;
  let histogramPending = Boolean(histogramHash);
  let maximum = 0;
  let bins = [];
  let setting = settings.value;
  let reading = document.getElementById("explainer-reading").valueAsNumber;
  const redrawHistogram = () => {
    if (bins.length) renderHistogram(bins, maximum, reading);
  };
  const render = () => {
    const data = histograms?.get(setting);
    const policies = data?.policies ?? (setting === "all" ? pooled : null);
    const label = settings.options[settings.selectedIndex]?.text ?? "";
    view.hidden = !policies;
    if (!policies) {
      status.textContent = histogramPending ? "Loading policy results for " + label + "…"
        : "Policy results for " + label + " are unavailable. Select All settings to see the published comparison.";
      return;
    }
    settingLabel.textContent = label;
    view.classList.toggle("has-policy-histogram", Boolean(data));
    histogramFigure.hidden = !data;
    fallbackFigure.hidden = Boolean(data);
    status.textContent = data ? "" : histogramPending ? "Loading the display histogram…"
      : "Showing the approved All settings comparison. The histogram and setting-specific summaries are unavailable.";
    updateStrategyLabels(policies);
    const row = policies.get(choices.querySelector("input:checked").value);
    const rationale = document.getElementById("policy-rationale");
    if (row.id === "abg_all") {
      rationale.textContent = "Everyone receives an ABG. The comparison uses this strategy to estimate how many ABGs the other strategies might avert.";
    } else if (row.id.startsWith("cap_")) {
      const cap = row.id.slice(4) + "%";
      rationale.textContent = "At each display classified from TcCO₂ alone, the modeled chance of a wrong call is at most " + cap + ". Displays that do not qualify trigger an ABG.";
    } else {
      rationale.textContent = "This rule uses a fixed referral window. Both ends of the window trigger an ABG.";
    }
    renderOutcomes(row);
    if (data) {
      renderRegions(row, histogramFigure.querySelector(".policy-histogram-key"));
      bins = histogramBins(data.group, row);
      renderBinTable(bins);
      redrawHistogram();
    } else {
      renderRegions(row, fallbackFigure.querySelector(".policy-overflow"));
      renderStrip(row);
    }
  };
  choices.addEventListener("change", render);
  document.addEventListener("research-selection", ({ detail }) => {
    const settingChanged = setting !== detail.setting;
    reading = detail.reading;
    setting = detail.setting;
    if (settingChanged) render();
    else if (histograms) markReading(reading);
  });
  render();
  if (!histogramHash) return;
  try {
    histograms = checkedHistograms(
      await verifiedPublicAsset(histogramAsset, histogramHash), pooledHash, pooled,
    );
  } catch {
    // The verified pooled summary remains usable if the optional histogram fails.
  }
  histogramPending = false;
  if (histograms) {
    const totals = [...histograms.values()].flatMap(({ group }) => group.total);
    maximum = Math.ceil(Math.max(...totals) / 100) * 100;
    new ResizeObserver(redrawHistogram).observe(histogram);
  }
  render();
}

// A release pin comes only from the staged page. With no pooled pin the static section stands alone.
const hashes = JSON.parse(document.getElementById("lookup-hashes").textContent);
function assetHash(name) {
  return typeof hashes[name] === "string" && /^[a-f0-9]{64}$/.test(hashes[name]) ? hashes[name] : null;
}
const pooledHash = assetHash(pooledAsset);
if (pooledHash) enableExplorer(pooledHash, assetHash(histogramAsset));
