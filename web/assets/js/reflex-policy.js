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
const outcomeLabels = {
  trueNegatives: "correctly rule out hypercapnia in",
  misses: "miss it in",
  truePositives: "correctly identify hypercapnia in",
  falsePositives: "give a false-positive result in",
  referrals: "call for an ABG in",
  abgPositive: "show hypercapnia in",
  abgNegative: "rule it out in",
  averted: "would avoid",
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
    if (!row.outcomes || Object.keys(row.outcomes).length !== Object.keys(outcomeLabels).length)
      throw Error("Unexpected policy outcomes.");
    for (const metric of Object.keys(outcomeLabels)) {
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
  if (reading < 20 || reading > 100)
    return row.id !== "abg_all" && (reading < 20 ? side === "negative" : side === "positive");
  const range = row[side];
  return range && range[0] <= reading && reading <= range[1];
}

function checkedHistograms(doc, pooledHash, pooledPolicies) {
  const populationKeys = [...settings.options].map((option) => option.value);
  if (doc.version !== "reflex_abg_histograms_v2" || doc.pooled_policy_sha256 !== pooledHash ||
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
  labels.setAttribute("role", "group");
  labels.setAttribute("aria-label", "Decisions for usable whole-number TcCO₂ displays");
  const band = referralRange(row);
  let limits;
  if (row.id === "abg_all") {
    limits = { negative: "None", refer: "All readings", positive: "None" };
  } else if (band) {
    limits = {
      negative: "<" + band[0] + " mmHg",
      refer: displayInterval(band) + " mmHg",
      positive: ">" + band[1] + " mmHg",
    };
  } else {
    limits = {
      negative: "≤" + (row.negative?.[1] ?? 19) + " mmHg",
      refer: "None",
      positive: "≥" + (row.positive?.[0] ?? 101) + " mmHg",
    };
  }
  for (const [call, limit] of Object.entries(limits)) {
    const label = document.createElement("span");
    label.className = "policy-key " + call;
    label.textContent = callLabels[call] + " · " + limit;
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
  const estimate = (metric) => {
    const [low, median, high] = row.outcomes[metric];
    let interval;
    if (low !== null && high !== null) interval = low + "–" + high;
    else if (low === null && high === null) interval = "interval unavailable";
    else interval = low === null ? "lower limit unavailable, upper " + high : "lower " + low + ", upper limit unavailable";
    const value = document.createElement("strong");
    value.textContent = median + " (" + interval + ")";
    const result = document.createElement("span");
    result.dataset.metric = metric;
    result.append(outcomeLabels[metric] + " ", value);
    return result;
  };

  const classifications = document.createElement("p");
  const band = referralRange(row);
  let policy;
  if (row.id === "abg_all") {
    policy = "This policy obtains a confirmatory ABG for every usable TcCO₂ reading.";
  } else if (band) {
    policy = "This policy obtains a confirmatory ABG when TcCO₂ is " + displayInterval(band)
      + " mmHg. It classifies lower readings as negative and higher readings as positive.";
  } else {
    const lastNegative = row.negative?.[1] ?? 19;
    policy = "This policy classifies every usable TcCO₂ reading without a confirmatory ABG. "
      + "It classifies readings of " + lastNegative + " mmHg or lower as negative and readings of "
      + (lastNegative + 1) + " mmHg or higher as positive.";
  }
  classifications.append(policy + " Per 100 patient-weighted testing occasions, TcCO₂ alone would ",
    estimate("trueNegatives"), " and ", estimate("misses"), ". It would ",
    estimate("truePositives"), " and ", estimate("falsePositives"), ".");
  const referrals = document.createElement("p");
  referrals.append("The policy would ", estimate("referrals"), " of the 100 occasions. An ABG would ",
    estimate("abgPositive"), " and ", estimate("abgNegative"), ". Compared with testing everyone, this policy ",
    estimate("averted"), " ABGs.");
  document.getElementById("policy-outcomes").replaceChildren(classifications, referrals);
}

const plotTop = 76;
const plotBottom = plotTop + 129;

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

function renderTailTotals(bins, width) {
  const description = svgMark(histogram, "desc", { id: "policy-tail-description" });
  const tails = svgMark(histogram, "g", { id: "policy-tail-totals" });
  const summaries = [];
  for (const bin of [bins[0], bins[bins.length - 1]]) {
    const range = bin.label + " mmHg";
    const frequency = per100(bin.mass) + " per 100";
    const decision = callLabels[bin.call];
    const spoken = [range, frequency, decision].join(", ") + ".";
    summaries.push(spoken);
    const group = svgMark(tails, "g", { "data-tail": bin.overflow, role: "group", "aria-label": spoken });
    const left = bin.overflow === "below";
    const anchor = { x: left ? 3 : width - 3, "text-anchor": left ? "start" : "end" };
    svgMark(group, "text", { ...anchor, class: "policy-tail-range", y: 15 }, range);
    svgMark(group, "text", { ...anchor, y: 34 }, frequency);
    svgMark(group, "text", { ...anchor, y: 53 }, decision);
  }
  description.textContent = summaries.join(" ");
}

function renderHistogram(bins, maximum, reading) {
  const width = Math.round(histogram.getBoundingClientRect().width);
  if (width <= 60) return;
  const x = (display) => overviewX(width, display);
  const y = (mass) => plotBottom - mass / maximum * (plotBottom - plotTop);
  const barWidth = (x(21) - x(20)) * 0.9;
  histogram.replaceChildren();
  const height = plotBottom + 44;
  histogram.setAttribute("viewBox", `0 0 ${width} ${height}`);
  histogram.setAttribute("height", height);
  svgMark(histogram, "title", { id: "policy-histogram-title" },
    "Modeled TcCO₂ display histogram for " + settingLabel.textContent);
  renderTailTotals(bins, width);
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
      class: "policy-histogram-grid", x1: x(20) - barWidth / 2, x2: x(100) + barWidth / 2,
      y1: y(tick), y2: y(tick),
    });
    svgMark(histogram, "text", { ...labels, x: x(20) - barWidth / 2 - 5, y: y(tick) + 4,
      "text-anchor": "end" }, tick / 100);
  }
  for (const display of [20, 40, 60, 80, 100]) {
    svgMark(histogram, "text", { ...labels, x: x(display), y: plotBottom + 16 }, display);
  }
  svgMark(histogram, "text", { ...labels, x: x(60), y: plotBottom + 36 }, "Displayed TcCO₂ (mmHg)");

  for (const { display, label, call, mass, error, errorMass } of bins.slice(1, -1)) {
    const left = x(display) - barWidth / 2;
    const part = svgMark(histogram, "g", {});
    const bar = svgMark(part, "rect", {
      x: left, y: y(mass), width: barWidth, height: plotBottom - y(mass),
      "data-bin": display, "data-call": call,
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
    label.textContent = range ? "ABG at " + displayInterval(range) + " mmHg" : "No displays referred";
  }
}

async function enableExplorer(pooledHash, histogramHash) {
  status.textContent = "Loading policy summaries…";
  let pooled;
  try {
    const doc = await verifiedPublicAsset(pooledAsset, pooledHash);
    if (doc.version !== "pooled_reflex_abg_v2" || doc.setting !== "all")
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
    document.getElementById("policy-bin-details").hidden = !data;
    status.textContent = data ? "" : histogramPending ? "Loading the display histogram…"
      : "Showing the approved All settings comparison. The histogram and setting-specific summaries are unavailable.";
    updateStrategyLabels(policies);
    const row = policies.get(choices.querySelector("input:checked").value);
    renderOutcomes(row);
    if (data) {
      renderRegions(row, histogramFigure.querySelector(".policy-histogram-key"));
      bins = histogramBins(data.group, row);
      renderBinTable(bins);
      redrawHistogram();
    } else {
      const note = fallbackFigure.querySelector(".policy-overflow");
      note.textContent = row.id === "abg_all" ? "All displays refer for an ABG, including those below 20 or above 100 mmHg."
        : "Displays below 20 mmHg count as negative. Displays above 100 mmHg count as positive.";
      renderRegions(row, note);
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
    const totals = [...histograms.values()].flatMap(({ group }) => group.total.slice(1, -1));
    maximum = Math.max(100, Math.ceil(Math.max(...totals) / 100) * 100);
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
