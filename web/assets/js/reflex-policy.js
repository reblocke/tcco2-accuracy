import { verifiedPublicAsset } from "./public-prediction.js";

const asset = "pooled-reflex-abg.json";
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

function checkedPolicies(document) {
  if (document.version !== "pooled_reflex_abg_v1" || document.setting !== "all" ||
      !Array.isArray(document.policies) || document.policies.length !== radios.length)
    throw Error("Unsupported policy summary.");
  const policies = new Map(document.policies.map((row) => [row.id, row]));
  for (const radio of radios) {
    const row = policies.get(radio.value);
    if (!row) throw Error("Missing strategy.");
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
  }
  return policies;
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

function renderStrip(row) {
  const strip = document.getElementById("policy-strip");
  const labels = document.getElementById("policy-regions");
  const regions = { negative: row.negative, refer: referralRange(row), positive: row.positive };
  // Put boundaries halfway between integer displays; 20 and 100 are full cells.
  strip.replaceChildren();
  labels.replaceChildren();
  for (const [call, range] of Object.entries(regions)) {
    const label = document.createElement("span");
    label.className = "policy-key " + call;
    const interval = range ? displayInterval(range) : "none";
    label.textContent = callLabels[call] + " · " + interval;
    labels.append(label);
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

async function enableExplorer(hash) {
  status.textContent = "Loading the pooled policy summary…";
  try {
    const policies = checkedPolicies(await verifiedPublicAsset(asset, hash));
    for (const radio of radios) {
      const label = radio.closest("label").querySelector(".policy-choice-range");
      if (!label) continue;
      const range = referralRange(policies.get(radio.value));
      label.textContent = range ? "ABG at " + displayInterval(range) + " mmHg" : "ABG outside 20–100 mmHg";
    }
    const render = () => {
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
      renderStrip(row);
      renderOutcomes(row);
    };
    render();
    choices.addEventListener("change", render);
    view.hidden = false;
    status.textContent = "";
  } catch {
    status.textContent = "The policy summary could not be verified. The earlier reviewed policy tables are linked below.";
  }
}

// A release pin comes only from the staged page. With no pin the static section stands alone.
const hash = JSON.parse(document.getElementById("lookup-hashes").textContent)[asset];
if (typeof hash === "string" && /^[a-f0-9]{64}$/.test(hash)) enableExplorer(hash);
