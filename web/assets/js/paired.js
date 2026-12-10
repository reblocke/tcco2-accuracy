import { showDistribution, reportLabel, hasInterval } from "./distribution.js";
import { showInterpretation } from "./prediction.js";
import { loadPublicPrediction, predictionModel } from "./public-prediction.js";

const el = (id) => document.getElementById(id);
let release = { lookup: null, plots: null, error: "" };

function render() {
  const input = el("lookup-tc"),
    t = input.valueAsNumber,
    setting = el("lookup-setting").value;
  const { lookup, error: failure } = release;
  el("lookup-values").hidden = true;
  el("neighbors").replaceChildren();
  showInterpretation(el("lookup-interpretation"), null);
  el("lookup-status").textContent = failure;
  if (!input.value || !Number.isInteger(t) || t < 20 || t > 100 || !lookup) {
    showDistribution(el("lookup-chart"), null, el("lookup-tails"));
    if (!failure)
      el("lookup-status").textContent = !input.value
        ? "Enter a reading from 20 to 100 mmHg."
        : !lookup
          ? "Loading predictions…"
          : "Choose a whole-number reading from 20 to 100 mmHg.";
    if (Number.isFinite(t) && t > 20 && t < 100 && !Number.isInteger(t)) {
      for (const n of [Math.floor(t), Math.ceil(t)]) {
        const b = document.createElement("button");
        b.textContent = n + " mmHg";
        b.onclick = () => {
          input.value = n;
          render();
        };
        el("neighbors").append(b);
      }
    }
    return;
  }
  const model = predictionModel(release, setting, t);
  const [lo, median, hi] = model.report.quantiles.map((pair) => reportLabel(pair));
  const resolved = hasInterval(model.q);
  const bounds = resolved ? lo + " to " + hi + " mmHg" : "Unresolved";
  el("lookup-bounds").textContent = bounds;
  el("lookup-estimates").textContent = model.q?.[1] == null
    ? "Median unresolved" : "Median " + median + " mmHg";
  el("lookup-values").hidden = false;
  if (resolved) {
    showInterpretation(el("lookup-interpretation"), {
      source: "trinetx",
      setting,
      reading: String(t),
      bounds,
      brief: true,
    });
  }
  showDistribution(el("lookup-chart"), model, el("lookup-tails"));
}
el("lookup-tc").addEventListener("input", render);
el("lookup-setting").addEventListener("change", render);
render();
await loadPublicPrediction((next) => {
  release = next;
  render();
});
