import { reportLabel, showDistribution } from "./distribution.js";
import { loadPublicPrediction, predictionModel } from "./public-prediction.js";
import { createReadingOverview } from "./reading-overview.js";

const element = (id) => document.getElementById(id);
const readingInput = element("explainer-reading");
const slider = element("explainer-slider");
const settings = element("explainer-setting");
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
  renderOverview();
}

function describePrediction(model) {
  const caption = element("explainer-interpretation");
  if (!model) {
    caption.textContent = "";
    return;
  }
  const [lower, median, upper] = model.report.quantiles;
  const intro = `With an observed TcCO₂ value of ${model.tc} mmHg, `;
  const center = median ? `the predicted median PaCO₂ is ${reportLabel(median)} mmHg` : "";
  const interval = lower && upper
    ? `a 95% prediction interval of ${reportLabel(lower)} to ${reportLabel(upper)} mmHg`
    : "";
  if (center && interval) {
    caption.textContent = intro + `${center}, with ${interval}.`;
  } else if (center) {
    caption.textContent = intro + `${center}. The interval is unresolved.`;
  } else if (interval) {
    caption.textContent = intro + `the model gives ${interval} for PaCO₂. The median is unresolved.`;
  } else {
    caption.textContent = intro + "the predicted median PaCO₂ and its prediction interval are unresolved.";
  }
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
  element("overview-setting").textContent = label;
  const values = rangeLabels(row);
  const risks = row.report.probabilities.map((pair) => reportLabel(pair, true));
  element("overview-selection").textContent =
    "At TcCO₂ " + reading + " mmHg, median PaCO₂ is " + values.median +
    " (95% prediction interval " + values.interval + "). The probabilities of reaching 45 and 52 mmHg are " +
    risks[0] + " and " + risks[1] + ", respectively.";
  updateOverview(rows, reading, threshold, label, {
    ...release.plots.groups[setting].reference,
    max: release.plots.referenceMax,
  });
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
  });
  const loading = release.lookup ? "" : "Loading predictions…";
  element("explainer-status").textContent = release.error || (valid ? loading : "Choose a whole-number reading from 20 to 100 mmHg.");
  element("explainer-findings").hidden = !model;
  element("explainer-findings").classList.toggle("summary-only", Boolean(model && !release.plots));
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
  describePrediction(model);
  renderOverview();
  document.dispatchEvent(new CustomEvent("research-selection", {
    detail: { setting, reading: valid ? reading : null },
  }));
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
element("explainer-reset").addEventListener("click", () => {
  selection.setting = "all";
  selection.threshold = 45;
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
