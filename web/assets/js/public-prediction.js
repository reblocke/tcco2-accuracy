import { reportLabel } from "./distribution.js";

const assets = new Map();
const pressures = Array.from({ length: 4001 }, (_, i) => i / 16);
const densityScale = 100000;

async function fetchVerified(name, expectedHash) {
  const response = await fetch("assets/data/" + name);
  if (!response.ok) throw Error("Lookup unavailable. Retry loading it.");
  const bytes = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hash = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (hash !== expectedHash) throw Error("Lookup revision mismatch. Reload the page.");
  return JSON.parse(new TextDecoder().decode(bytes));
}

// Only the public, hash-pinned assets share requests. Uploaded files bypass this cache.
export function verifiedPublicAsset(name, expectedHash) {
  const key = name + ":" + expectedHash;
  if (!assets.has(key)) {
    const request = fetchVerified(name, expectedHash).catch((error) => {
      assets.delete(key);
      throw error;
    });
    assets.set(key, request);
  }
  return assets.get(key);
}

function preparePlots(chart, lookup, expectedLookupHash) {
  if (chart.version !== "trinetx_display_v1" || chart.lookup_sha256 !== expectedLookupHash)
    throw Error("Plot and lookup revisions differ.");
  const groups = {};
  for (const [setting, summary] of Object.entries(lookup.groups)) {
    const group = chart.groups[setting];
    if (!group || group.posterior !== summary.posterior)
      throw Error("Plot and setting revisions differ.");
    const offsets = group.relative.map((_, i) => group.offset_start + i / 4);
    // Normalize the full released offset grid before any view clips the curve.
    const area = group.relative.reduce((sum, v, i) => i
      ? sum + (group.relative[i - 1] + v) * (offsets[i] - offsets[i - 1]) / 2
      : sum, 0);
    if (!Number.isFinite(area) || area <= 0)
      throw Error("Invalid released likelihood scale.");
    groups[setting] = {
      rows: group.rows,
      reference: {
        x: pressures,
        density: group.prior_density.map((v) => v / densityScale),
      },
      curve: { x: offsets, density: group.relative },
      scaledLikelihood: group.relative.map((v) => v / area),
    };
  }
  const referenceMax = Math.max(...Object.values(groups).map(
    (group) => Math.max(...group.reference.density)
  ));
  return { groups, referenceMax };
}

// Notify the caller as each verified layer becomes available, independently of chart input.
export async function loadPublicPrediction(onUpdate) {
  let lookup;
  let hashes;
  try {
    hashes = JSON.parse(document.getElementById("lookup-hashes").textContent);
    lookup = await verifiedPublicAsset("conditional-lookup.json", hashes["conditional-lookup.json"]);
    if (lookup.source !== "trinetx" || lookup.version !== "conditional_lookup_v3")
      throw Error("Unsupported public release.");
  } catch {
    onUpdate({
      lookup: null,
      plots: null,
      error: "The prediction lookup could not be verified. Reload the page.",
    });
    return;
  }
  onUpdate({ lookup, plots: null, error: "" });
  let plots;
  try {
    const chart = await verifiedPublicAsset("prediction-plots.json", hashes["prediction-plots.json"]);
    plots = preparePlots(chart, lookup, hashes["conditional-lookup.json"]);
  } catch {
    onUpdate({
      lookup,
      plots: null,
      error: "The chart could not be verified. Showing the verified summary.",
    });
    return;
  }
  onUpdate({ lookup, plots, error: "" });
}

// Use the same pressure and density scales in every setting at this exact reading.
function comparisonScales(groups, index) {
  const settings = Object.values(groups);
  const rows = settings.map((group) => group.rows[index]);
  const peak = Math.max(
    ...settings.map((group) => Math.max(...group.reference.density)),
    ...settings.map((group) => Math.max(...group.scaledLikelihood)),
    ...rows.map((row) => Math.max(...row.density) / densityScale),
  );
  return {
    view: [
      Math.min(...rows.map((row) => row.view[0])),
      Math.max(...rows.map((row) => row.view[1])),
    ],
    densityMax: Math.ceil(peak * 100) / 100,
  };
}

export function predictionModel(release, setting, reading, options = {}) {
  if (!Number.isInteger(reading) || reading < 20 || reading > 100) return null;
  const index = reading - 20;
  const row = release?.lookup?.groups[setting]?.rows?.[index];
  if (!row) return null;
  const model = {
    title: "PaCO₂ given TcCO₂ " + reading + " mmHg",
    q: row.interval,
    tails: row.tails,
    report: row.report,
    tc: reading,
    endpointLabel: (_, i) => reportLabel(row.report.quantiles[i]),
    kind: "summary",
    compareSettings: options.compareSettings,
    active: options.active,
    onThresholdChange: options.onThresholdChange,
  };
  if (!release.plots) return model;
  const group = release.plots.groups[setting];
  const drawing = group.rows[index];
  return {
    ...model,
    kind: "posterior",
    x: pressures,
    view: drawing.view,
    curve: group.curve,
    display: {
      x: pressures,
      prior_density: group.reference.density,
      posterior_density: drawing.density.map((v) => v / densityScale),
    },
    ...(options.compareSettings ? {
      ...comparisonScales(release.plots.groups, index),
      likelihoodDensity: group.scaledLikelihood,
    } : {}),
  };
}
