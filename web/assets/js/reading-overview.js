const firstReading = 20;
const lastReading = 100;
const xLeft = 44;
const rightMargin = 22;

export function overviewX(width, reading) {
  return xLeft + (reading - firstReading) * (width - rightMargin - xLeft) / (lastReading - firstReading);
}

const svgNS = "http://www.w3.org/2000/svg";

function mark(parent, name, attributes, text) {
  const element = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

// A numerical hold applies to one field, independently of its neighbors and the other series.
function qualified(row, field, index) {
  const quantile = field === "interval";
  const bracket = row?.report?.[quantile ? "quantiles" : "probabilities"]?.[index];
  const value = row?.[field]?.[index];
  return Array.isArray(bracket) && bracket.length === 2 && bracket.every(Number.isFinite)
    && Number.isFinite(value) ? value : null;
}

function qualifiedRuns(rows, values) {
  const runs = [];
  let run = [];
  rows.forEach((row, i) => {
    const result = values(row);
    if (result.every(Number.isFinite)) {
      run.push([firstReading + i, ...result]);
    } else if (run.length) {
      runs.push(run);
      run = [];
    }
  });
  if (run.length) runs.push(run);
  return runs;
}

const pressureColor = "#193f3c";
const tails = [
  { index: 0, cutoff: 45, labelAt: 44, color: "#00645c", dash: "none" },
  { index: 1, cutoff: 52, labelAt: 55, color: "#80451f", dash: "5 3" },
];

function drawFrame(svg, rows, width, reference) {
  const pressure = svg.dataset.panel === "pressure";
  const referenceWidth = pressure ? Math.min(86, width * 0.18) : 0;
  const plotWidth = width - referenceWidth;
  const left = xLeft, right = overviewX(plotWidth, lastReading);
  const top = 25, bottom = 153, height = 198;
  const maximum = pressure ? 120 : 100;
  const x = (reading) => overviewX(plotWidth, reading);
  const y = (value) => bottom - value / maximum * (bottom - top);
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("height", height);
  const labelStyle = { "font-size": 12, fill: "#384e50" };
  const referenceRight = width - 7;
  for (const tick of pressure ? [0, 30, 60, 90, 120] : [0, 25, 50, 75, 100]) {
    mark(svg, "line", { class: "overview-grid", x1: left, x2: pressure ? referenceRight : right, y1: y(tick), y2: y(tick), stroke: "#cedbd8" });
    mark(svg, "text", { ...labelStyle, class: "overview-y-tick", x: left - 7, y: y(tick) + 4, "text-anchor": "end" },
      pressure ? tick : tick + "%");
  }
  for (const tick of [20, 40, 60, 80, 100]) {
    mark(svg, "text", { ...labelStyle, class: "overview-x-tick", x: x(tick), y: bottom + 17, "text-anchor": "middle" }, tick);
  }
  mark(svg, "text", { ...labelStyle, class: "overview-axis-title", x: left, y: 14 }, pressure ? "PaCO₂ (mmHg)" : "Probability");
  mark(svg, "text", { ...labelStyle, class: "overview-axis-title", x: (left + right) / 2, y: height - 5, "text-anchor": "middle" },
    "Observed TcCO₂ (mmHg)");

  // Join consecutive released samples only. An unavailable field starts a new subpath.
  const path = (run, index, command = "M") => run.map((p, i) =>
    (i ? "L" : command) + x(p[0]) + "," + y(p[index])).join(" ");
  const linePath = (run) => run.length === 1 ? path(run, 1) + " " + path(run, 1, "L") : path(run, 1);
  const series = [];
  if (pressure) {
    const intervals = qualifiedRuns(rows, (r) => [qualified(r, "interval", 0), qualified(r, "interval", 2)]);
    const band = intervals.map((run) => path(run, 1) + " " + path([...run].reverse(), 2, "L") + " Z").join(" ");
    mark(svg, "path", { class: "overview-band", d: band, fill: "#c6dfd8" });
    for (const run of intervals) {
      if (run.length === 1) {
        const [[reading, lower, upper]] = run;
        mark(svg, "line", { x1: x(reading), x2: x(reading), y1: y(lower), y2: y(upper), stroke: "#82a99f", "stroke-width": 2 });
      }
    }
    const medians = qualifiedRuns(rows, (r) => [qualified(r, "interval", 1)]);
    mark(svg, "path", { class: "overview-median", d: medians.map(linePath).join(" "),
      fill: "none", stroke: pressureColor, "stroke-width": 2.5, "stroke-linecap": "round" });

    // Reuse the main PaCO₂ scale and the released prior curve. Width encodes density.
    const referenceLeft = right + 14;
    mark(svg, "text", { ...labelStyle, class: "overview-axis-title", x: referenceRight, y: 14,
      "text-anchor": "end" }, "Reference density");
    mark(svg, "line", { class: "overview-reference-axis", x1: referenceLeft, x2: referenceRight,
      y1: bottom, y2: bottom, stroke: "#9fb1ac" });
    mark(svg, "line", { x1: referenceLeft, x2: referenceLeft, y1: top, y2: bottom, stroke: "#9fb1ac" });
    const referencePath = [];
    for (const [i, pressureValue] of reference.x.entries()) {
      if (pressureValue > maximum) break;
      const density = reference.density[i];
      const position = referenceLeft + density / reference.max * (referenceRight - referenceLeft);
      referencePath.push((i ? "L" : "M") + position.toFixed(2) + "," + y(pressureValue).toFixed(2));
    }
    mark(svg, "path", { class: "overview-reference-density", d: referencePath.join(" "),
      fill: "none", stroke: "#735b86", "stroke-width": 1.8, "stroke-dasharray": "5 3" });
  } else {
    for (const tail of tails) {
      const probability = (row) => {
        const value = qualified(row, "tails", tail.index);
        return value === null ? null : 100 * value;
      };
      const runs = qualifiedRuns(rows, (r) => [probability(r)]);
      const line = mark(svg, "path", { class: "overview-tail-" + tail.cutoff, d: runs.map(linePath).join(" "),
        fill: "none", stroke: tail.color, "stroke-width": 2, "stroke-dasharray": tail.dash, "stroke-linecap": "round" });
      const at = probability(rows[tail.labelAt - firstReading]);
      let label;
      if (at !== null) {
        const first = tail.index === 0;
        label = mark(svg, "text", { class: "overview-series-label for-" + tail.cutoff, x: x(tail.labelAt) + (first ? -4 : 5),
          y: y(at) + (first ? -7 : 12), "text-anchor": first ? "end" : "start", fill: tail.color,
          "font-size": 12, "font-weight": 600, stroke: "#fff", "stroke-width": 3, "paint-order": "stroke" }, "≥" + tail.cutoff);
      }
      series.push({ ...tail, line, label });
    }
  }

  const cursor = mark(svg, "line", { class: "overview-cursor", y1: top, y2: bottom,
    stroke: "#52676a", "stroke-width": 1.5, "stroke-dasharray": "2 3" });
  const markers = mark(svg, "g", { "aria-hidden": "true" });
  function select(reading, threshold) {
    const position = x(reading);
    const row = rows[reading - firstReading];
    cursor.setAttribute("x1", position);
    cursor.setAttribute("x2", position);
    markers.replaceChildren();
    function point(value, name, color, active) {
      if (!Number.isFinite(value)) return;
      mark(markers, "circle", { class: "overview-point for-" + name + (active ? " is-emphasized" : ""),
        cx: position, cy: y(value), r: active ? 4.5 : 3.5, fill: color, stroke: "#fff", "stroke-width": 1.5 });
    }
    if (pressure) point(qualified(row, "interval", 1), "median", pressureColor, true);
    for (const tail of series) {
      const active = threshold === tail.cutoff;
      tail.line.classList.toggle("is-emphasized", active);
      tail.line.setAttribute("stroke-width", active ? 3 : 2);
      tail.label?.classList.toggle("is-emphasized", active);
      const value = qualified(row, "tails", tail.index);
      if (value !== null) point(100 * value, tail.cutoff, tail.color, active);
    }
  }
  function readingAt(clientX, clientY) {
    const screen = svg.getScreenCTM();
    if (!screen) return null;
    const p = new DOMPoint(clientX, clientY).matrixTransform(screen.inverse());
    if (pressure && p.x > right + 5) return null;
    return Math.round(firstReading + (p.x - left) * (lastReading - firstReading) / (right - left));
  }
  return { select, readingAt };
}

export function createReadingOverview(host, onSelect) {
  const panels = [...host.querySelectorAll("svg[data-panel]")].map((svg) => ({ svg, frame: null, width: 0 }));
  let currentRows = null, currentReading = null, currentThreshold = 45, currentSetting = "";
  let reference = null;
  function render() {
    for (const panel of panels) {
      const { svg } = panel;
      if (!currentRows) {
        if (panel.frame) svg.replaceChildren();
        panel.frame = null;
        svg.setAttribute("aria-disabled", "true");
        svg.removeAttribute("aria-valuenow");
        svg.removeAttribute("aria-valuetext");
        continue;
      }
      const width = Math.round(svg.getBoundingClientRect().width);
      if (width <= 60) continue;
      if (!panel.frame || width !== panel.width || panel.rows !== currentRows) {
        panel.frame = drawFrame(svg, currentRows, width, reference);
        panel.rows = currentRows;
        panel.width = width;
      }
      panel.frame.select(currentReading, currentThreshold);
      svg.removeAttribute("aria-disabled");
      svg.setAttribute("aria-valuenow", currentReading);
      svg.setAttribute("aria-valuetext", currentReading + " mmHg, " + currentSetting);
    }
  }
  function request(reading) {
    if (!currentRows || !Number.isInteger(reading)) return;
    const clamped = Math.max(firstReading, Math.min(lastReading, reading));
    if (clamped !== currentReading) onSelect(clamped);
  }
  for (const panel of panels) {
    const { svg } = panel;
    svg.style.width = "100%";
    svg.style.touchAction = "pan-y pinch-zoom";
    svg.addEventListener("keydown", (event) => {
      if (!currentRows || event.altKey || event.metaKey || event.ctrlKey) return;
      const keys = { Home: firstReading, End: lastReading, ArrowRight: currentReading + 1, ArrowUp: currentReading + 1,
        ArrowLeft: currentReading - 1, ArrowDown: currentReading - 1, PageUp: currentReading + 10, PageDown: currentReading - 10 };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      request(keys[event.key]);
    });
    let pointer = null;
    const selectAt = (event) => request(panel.frame?.readingAt(event.clientX, event.clientY));
    svg.addEventListener("pointerdown", (event) => {
      if (!panel.frame || !event.isPrimary || event.button !== 0) return;
      pointer = { id: event.pointerId, x: event.clientX, y: event.clientY, dragging: event.pointerType !== "touch" };
      svg.setPointerCapture(event.pointerId);
      if (pointer.dragging) selectAt(event);
    });
    svg.addEventListener("pointermove", (event) => {
      if (pointer?.id !== event.pointerId) return;
      if (!pointer.dragging) {
        const dx = Math.abs(event.clientX - pointer.x), dy = Math.abs(event.clientY - pointer.y);
        if (Math.max(dx, dy) < 5) return;
        if (dy >= dx) { pointer = null; return; }
        pointer.dragging = true;
      }
      selectAt(event);
    });
    svg.addEventListener("pointerup", (event) => {
      if (pointer?.id === event.pointerId) selectAt(event);
      pointer = null;
    });
    svg.addEventListener("lostpointercapture", () => { pointer = null; });
    svg.addEventListener("pointercancel", () => { pointer = null; });
  }
  const observer = new ResizeObserver(render);
  for (const panel of panels) observer.observe(panel.svg);
  return (rows, reading, threshold, settingLabel, referenceDensity = null) => {
    reference = referenceDensity;
    const valid = Number.isInteger(reading) && reading >= firstReading && reading <= lastReading;
    currentRows = valid && rows?.length === lastReading - firstReading + 1 ? rows : null;
    currentReading = reading;
    currentThreshold = threshold;
    currentSetting = settingLabel;
    render();
  };
}
