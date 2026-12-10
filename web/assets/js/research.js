import { reportLabel, showDistribution } from "./distribution.js";
import { loadPublicPrediction, predictionModel } from "./public-prediction.js";
import { createReadingOverview } from "./reading-overview.js";

const element = (id) => document.getElementById(id);
const readingInput = element("explainer-reading");
const slider = element("explainer-slider");
const settings = element("explainer-setting");
const methods = element("explainer-method");
const likelihood = element("explainer-likelihood");
const distribution = element("explainer-distribution");
const tails = element("explainer-tails");
const manuscript = element("reviewed-figure");
const selection = { setting: "all", reading: 47, threshold: 45 };
let release = { lookup: null, plots: null, error: "" };

function chooseReading(reading) {
  selection.reading = reading;
  readingInput.value = String(reading);
  render();
}

const updateOverview = createReadingOverview(element("explainer-overview"), chooseReading);

function settingName(key) {
  return Array.from(settings.options).find((option) => option.value === key).text;
}

function rangeLabels(row) {
  const [lower, median, upper] = row.report.quantiles;
  return {
    median: median ? reportLabel(median) + " mmHg" : "Unresolved",
    interval: lower && upper ? reportLabel(lower) + " to " + reportLabel(upper) + " mmHg" : "Unresolved",
  };
}

function changeThreshold(threshold) {
  selection.threshold = threshold;
  describePrediction();
  renderOverview();
}

function describePrediction() {
  const { setting, reading, threshold } = selection;
  const row = release.lookup?.groups[setting]?.rows[reading - 20];
  const caption = element("explainer-interpretation");
  if (!row || !release.plots) {
    caption.textContent = "";
    return;
  }
  const bracket = row.report.probabilities[threshold === 45 ? 0 : 1];
  const probability = bracket
    ? "the modeled chance of arterial CO₂ reaching " + threshold + " mmHg is " + reportLabel(bracket, true) + "."
    : "the probability at " + threshold + " mmHg did not meet the reporting criterion.";
  const band = row.report.quantiles[0] && row.report.quantiles[2]
    ? " The light band spans the middle 95% of predicted arterial values." : "";
  caption.textContent = "At a skin reading of " + reading + " mmHg, " + probability + band;
}

function renderOverview() {
  const { setting, reading, threshold } = selection;
  const rows = release.lookup?.groups[setting]?.rows;
  const available = Boolean(release.plots && rows && Number.isInteger(reading) && reading >= 20 && reading <= 100);
  element("reading-overview").hidden = !available;
  if (!available) {
    updateOverview(null, null, threshold, "");
    return;
  }

  const label = settingName(setting);
  const row = rows[reading - 20];
  const compareKey = setting === "all" ? "pft" : "all";
  const compareLabel = settingName(compareKey);
  const compareRow = release.lookup.groups[compareKey].rows[reading - 20];
  const probabilityIndex = threshold === 45 ? 0 : 1;
  const probability = (r) => reportLabel(r.report.probabilities[probabilityIndex], true);
  element("compare-setting").textContent = compareLabel + " at this reading";
  element("setting-comparison").textContent =
    "At " + reading + " mmHg, the modeled chance of PaCO₂ ≥" + threshold + " mmHg is " +
    probability(row) + " (" + label + ") and " + probability(compareRow) + " (" + compareLabel + ").";
  element("overview-setting").textContent = label;
  const values = rangeLabels(row);
  const risks = row.report.probabilities.map((pair) => reportLabel(pair, true));
  element("overview-selection").textContent =
    "At TcCO₂ " + reading + " mmHg, median PaCO₂ is " + values.median +
    " (95% prediction interval " + values.interval + "). The probabilities of reaching 45 and 52 mmHg are " +
    risks[0] + " and " + risks[1] + ", respectively.";
  updateOverview(rows, reading, threshold, label);
}

function render() {
  const { setting, reading, threshold } = selection;
  settings.value = setting;
  const valid = Number.isInteger(reading) && reading >= 20 && reading <= 100;
  if (valid) slider.value = String(reading);
  readingInput.setAttribute("aria-invalid", String(!valid));
  const model = predictionModel(release, setting, reading, {
    compareSettings: true,
    active: threshold,
    onThresholdChange: changeThreshold,
    showLikelihood: methods.open && likelihood.checked,
  });
  const loading = release.lookup ? "" : "Loading predictions…";
  element("explainer-status").textContent = release.error || (valid ? loading : "Choose a whole-number reading from 20 to 100 mmHg.");
  element("explainer-findings").hidden = !model;
  element("explainer-findings").classList.toggle("summary-only", Boolean(model && !release.plots));
  likelihood.disabled = !model || !release.plots;
  if (model) {
    const values = rangeLabels(model);
    element("explainer-median").textContent = values.median;
    element("explainer-interval").textContent = values.interval;
  } else {
    element("explainer-median").textContent = "";
    element("explainer-interval").textContent = "";
  }
  distribution.closest(".reading-figure").hidden = !release.plots;
  showDistribution(distribution, model, tails);
  describePrediction();
  renderOverview();
}

readingInput.addEventListener("input", () => {
  selection.reading = readingInput.valueAsNumber;
  render();
});
slider.addEventListener("input", () => chooseReading(slider.valueAsNumber));
settings.addEventListener("change", () => {
  selection.setting = settings.value;
  render();
});
likelihood.addEventListener("change", render);
methods.addEventListener("toggle", () => { if (likelihood.checked) render(); });
element("compare-setting").addEventListener("click", () => {
  selection.setting = selection.setting === "all" ? "pft" : "all";
  render();
});
for (const button of document.querySelectorAll("[data-ed-reading]")) {
  button.addEventListener("click", () => {
    selection.setting = "ed_inp";
    chooseReading(Number(button.dataset.edReading));
  });
}
element("explainer-reset").addEventListener("click", () => {
  selection.setting = "all";
  selection.threshold = 45;
  likelihood.checked = false;
  methods.open = false;
  showDistribution(distribution, null, tails);
  chooseReading(47);
});

element("prediction-example").hidden = false;
render();
loadPublicPrediction((next) => {
  release = next;
  if (next.plots) manuscript.open = false;
  render();
});
