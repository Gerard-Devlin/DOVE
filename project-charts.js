// Benchmark results transcribed from Tables 1-5 of the DOVE ICLR 2027 paper.
// Each row: [method, ratio, vmmeShort, vmmeMed, vmmeLong, vmmeOverall, egoSubset, egoTotal, lvb, mvbench, avgScore, relAcc]
const doveResults = {
  "LLaVA-OneVision": [
    ["Vanilla", "100%", 69.9, 56.7, 48.9, 58.5, 62.2, 60.3, 56.6, 58.3, 58.4, 100.0],
    ["FastV", "1%", 49.6, 47.1, 41.9, 46.2, 46.4, 47.7, 45.5, 48.5, 47.0, 80.5],
    ["VisionZip", "1%", 45.1, 44.0, 43.0, 44.0, 45.2, 44.1, 43.7, 40.4, 43.1, 73.8],
    ["FastVID", "1%", 46.3, 45.4, 43.2, 45.0, 44.2, 44.4, 45.2, 39.9, 43.6, 74.7],
    ["FlashVID", "1%", 49.1, 47.1, 44.3, 46.8, 52.8, 49.6, 46.1, 43.7, 46.6, 79.8],
    ["DOVE", "1%", 55.1, 50.3, 46.7, 50.7, 56.8, 54.1, 48.4, 49.7, 50.7, 86.8],
    ["FastV", "0.5%", 45.8, 46.2, 41.9, 44.6, 45.6, 45.3, 45.1, 45.9, 45.2, 77.4],
    ["VisionZip", "0.5%", 43.1, 43.9, 40.9, 42.6, 41.0, 41.4, 42.7, 39.7, 41.6, 71.2],
    ["FastVID", "0.5%", 45.4, 43.9, 41.9, 43.7, 40.8, 42.5, 43.7, 39.5, 42.4, 72.6],
    ["FlashVID", "0.5%", 43.2, 42.6, 41.6, 42.5, 40.0, 41.4, 43.2, 39.3, 41.6, 71.2],
    ["DOVE", "0.5%", 53.4, 47.0, 43.7, 48.0, 51.2, 49.9, 45.7, 46.0, 47.4, 81.2],
  ],
  "LLaVA-Video": [
    ["Vanilla", "100%", 77.0, 62.1, 53.3, 64.2, 59.4, 57.3, 59.5, 61.9, 60.7, 100.0],
    ["FastV", "1%", 52.7, 48.9, 44.7, 48.8, 38.2, 40.9, 46.5, 49.6, 46.5, 76.6],
    ["VisionZip", "1%", 45.9, 46.6, 41.8, 44.8, 30.4, 34.8, 44.6, 42.5, 41.7, 68.7],
    ["FastVID", "1%", 51.4, 48.8, 44.7, 48.3, 30.0, 35.7, 46.2, 43.3, 43.4, 71.5],
    ["FlashVID", "1%", 48.3, 48.0, 42.8, 46.4, 31.2, 36.2, 45.0, 43.1, 42.7, 70.3],
    ["DOVE", "1%", 61.8, 54.2, 48.4, 54.8, 44.8, 45.6, 47.8, 53.1, 50.3, 82.9],
    ["FastV", "0.5%", 50.7, 48.4, 44.0, 47.7, 35.2, 38.0, 45.1, 47.4, 44.5, 73.3],
    ["VisionZip", "0.5%", 46.4, 44.8, 42.1, 44.4, 28.4, 33.6, 44.0, 42.3, 41.1, 67.7],
    ["FastVID", "0.5%", 49.9, 48.6, 43.6, 47.4, 27.6, 34.2, 44.9, 42.2, 42.2, 69.5],
    ["FlashVID", "0.5%", 46.0, 45.3, 42.0, 44.4, 29.2, 33.9, 43.9, 42.0, 41.1, 67.7],
    ["DOVE", "0.5%", 57.6, 51.0, 46.2, 51.6, 39.6, 41.5, 48.2, 49.6, 47.7, 78.6],
  ],
  "Qwen3-VL": [
    ["Vanilla", "100%", 77.9, 63.3, 55.0, 65.4, 68.6, 68.6, 60.4, 68.6, 65.7, 100.0],
    ["FastV", "1%", 45.2, 47.0, 47.0, 46.4, 39.6, 48.2, 45.0, 41.8, 45.4, 69.0],
    ["VisionZip", "1%", 49.1, 47.1, 46.9, 47.7, 43.2, 48.6, 44.1, 43.4, 46.0, 69.9],
    ["FastVID", "1%", 51.1, 47.2, 47.9, 48.7, 43.2, 48.6, 46.4, 44.0, 46.9, 71.4],
    ["FlashVID", "1%", 53.7, 47.8, 47.7, 49.7, 49.0, 51.7, 47.2, 47.1, 48.9, 74.5],
    ["DOVE", "1%", 59.2, 51.0, 48.6, 52.9, 53.6, 55.4, 47.0, 52.4, 51.9, 79.0],
    ["FastV", "0.5%", 43.7, 45.7, 45.6, 45.0, 39.2, 47.5, 43.8, 39.9, 44.1, 67.0],
    ["VisionZip", "0.5%", 45.1, 46.0, 45.3, 45.5, 39.0, 45.3, 42.3, 41.2, 43.6, 66.3],
    ["FastVID", "0.5%", 45.2, 46.3, 44.4, 45.3, 39.0, 45.3, 43.4, 41.5, 43.9, 66.8],
    ["FlashVID", "0.5%", 49.1, 47.3, 46.7, 47.7, 42.0, 47.1, 43.4, 43.0, 45.3, 68.9],
    ["DOVE", "0.5%", 54.4, 47.9, 46.2, 49.5, 48.4, 52.5, 45.0, 47.7, 48.7, 74.1],
  ],
};

// Table 3: Evidence-volume ablation on LLaVA-OneVision at 1% retention.
// [label, VideoMME, EgoSchema, LongVideoBench, MVBench, RelAcc]
const evidenceAblation = [
  ["DOVE (full)", 50.7, 54.1, 48.4, 49.7, 86.8],
  ["w/o position coords", 50.0, 54.2, 48.1, 49.7, 86.5],
  ["w/o residual readout", 50.1, 54.0, 47.4, 49.4, 86.0],
  ["Mass Top-K", 48.8, 51.9, 46.0, 46.9, 82.9],
];

// Table 4: Alternative anchor-selection rules under the same DOVE geometry (LLaVA-OneVision, 1%).
const objectiveAblation = [
  ["Regularized D-optimal (Ours)", 50.7, 54.1, 48.4, 49.7, 86.8],
  ["FPS", 49.1, 53.9, 47.2, 49.5, 85.4],
  ["Farthest-first", 49.8, 53.0, 46.4, 49.6, 85.1],
  ["k-DPP MAP", 49.3, 51.4, 47.1, 49.4, 84.4],
];

// Table 5: Quality-efficiency comparison on LLaVA-OneVision (VideoMME).
// [name, ratio, tflops, visionMs, compMs, llmMs, prefillMs, prefillSpeedup, ttftMs, ttftSpeedup, avgScore, relAcc]
const efficiencyRows = [
  ["DOVE", "1%", 0.4, 259.9, 22.4, 30.9, 53.3, "9.3×", 313.3, "2.4×", 50.7, 86.8],
  ["FastV", "2%", 3.9, 259.5, 0.3, 66.8, 67.0, "7.4×", 326.5, "2.3×", 48.3, 82.7],
  ["FlashVID", "2%", 0.8, 259.5, 40.7, 38.9, 79.6, "6.2×", 339.2, "2.2×", 49.9, 85.4],
  ["Vanilla", "100%", 48.8, 260.3, null, 496.3, 496.3, "1.0×", 756.6, "1.0×", 58.4, 100.0],
];

const blue = "#2169d2";
const teal = "#138567";
const gray = "#9a9a9f";
const methodPalette = [
  ["DOVE", "#2169d2", "circle", ""],
  ["FlashVID", "#008777", "square", "6 3"],
  ["FastV", "#8754c4", "diamond", "4 3"],
  ["FastVID", "#b55c13", "triangle", "6 3"],
  ["VisionZip", "#596277", "cross", "3 3"],
];

const backboneOrder = ["LLaVA-OneVision", "LLaVA-Video", "Qwen3-VL"];
const ablationMetrics = [
  { key: "Rel. Acc.", index: 5, max: 100, ticks: ["0%", "25%", "50%", "75%", "100%"], format: v => v.toFixed(1) + "%" },
  { key: "VideoMME", index: 1, max: 60, ticks: ["0", "15", "30", "45", "60"], format: v => v.toFixed(1) },
  { key: "EgoSchema", index: 2, max: 60, ticks: ["0", "15", "30", "45", "60"], format: v => v.toFixed(1) },
  { key: "LongVideoBench", index: 3, max: 60, ticks: ["0", "15", "30", "45", "60"], format: v => v.toFixed(1) },
  { key: "MVBench", index: 4, max: 60, ticks: ["0", "15", "30", "45", "60"], format: v => v.toFixed(1) },
];

const benchmarkMetrics = [
  { key: "Rel. Acc.", index: 11, max: 100, ticks: ["0%", "25%", "50%", "75%", "100%"], format: v => v.toFixed(1) + "%" },
  { key: "Average", index: 10, max: 70, ticks: ["0", "17.5", "35", "52.5", "70"], format: v => v.toFixed(1) },
  { key: "VideoMME", index: 5, max: 70, ticks: ["0", "17.5", "35", "52.5", "70"], format: v => v.toFixed(1) },
  { key: "EgoSchema", index: 7, max: 70, ticks: ["0", "17.5", "35", "52.5", "70"], format: v => v.toFixed(1) },
  { key: "LongVideoBench", index: 8, max: 70, ticks: ["0", "17.5", "35", "52.5", "70"], format: v => v.toFixed(1) },
  { key: "MVBench", index: 9, max: 70, ticks: ["0", "17.5", "35", "52.5", "70"], format: v => v.toFixed(1) },
];

const formatScore = v => v.toFixed(1);
const formatPct = v => v.toFixed(1) + "%";
const formatMs = v => v.toFixed(1) + " ms";

function legend(entries) {
  return '<ul class="chart-legend">' + entries.map(([name, color]) =>
    `<li><span style="background:${color}"></span>${name}</li>`).join("") + "</ul>";
}

function card(title, subtitle, controls = "") {
  return `<header class="chart-heading"><div><h3>${title}</h3><p class="chart-subtitle">${subtitle}</p></div>${controls}</header>`;
}

function bars(rows, { max, ticks, format }) {
  const axis = `<div class="chart-scale" aria-hidden="true"><span></span><div class="chart-ticks">${ticks.map(tick => `<span>${tick}</span>`).join("")}</div></div>`;
  return `<div class="chart-bars" role="list">${axis}${rows.map(([name, value, color]) =>
    `<div class="chart-bar-line" role="listitem">
      <span class="chart-bar-label">${name}</span>
      <div class="chart-bar-track" aria-hidden="true"><div class="chart-bar-fill" style="--value:${Math.min(100, value / max * 100)}%;--series:${color}"></div></div>
      <span class="chart-bar-value">${format(value)}</span>
    </div>`).join("")}</div>`;
}

function chartMarker(shape, size, color) {
  const edge = size * .88;
  const corners = {
    diamond: `0,-${size} ${size},0 0,${size} -${size},0`,
    square: `-${edge},-${edge} ${edge},-${edge} ${edge},${edge} -${edge},${edge}`,
    triangle: `0,-${size} ${size},${edge} -${size},${edge}`,
    down: `-${size},-${edge} ${size},-${edge} 0,${size}`,
  };
  if (shape === "cross") {
    return `<path d="M-${edge},-${edge}L${edge},${edge}M-${edge},${edge}L${edge},-${edge}" stroke="${color}" stroke-width="1.85" stroke-linecap="round"/>`;
  }
  if (shape === "circle") return `<circle r="${size}" fill="${color}" stroke="#fff" stroke-width="1"/>`;
  return `<polygon points="${corners[shape]}" fill="${color}" stroke="#fff" stroke-width="1"/>`;
}

function seriesLegend(series) {
  return `<ul class="chart-legend chart-series-legend">${series.map(([name, color, shape, dash, points]) =>
    `<li><svg viewBox="-12 -6 24 12" width="24" height="12" aria-hidden="true">
      ${points.length > 1 ? `<path d="M-11 0H11" stroke="${color}" stroke-width="1.6" stroke-dasharray="${dash}"/>` : ""}
      ${chartMarker(shape, 4.3, color)}</svg>${name}</li>`).join("")}</ul>`;
}

function watchChartGrowth(plot) {
  if (!("IntersectionObserver" in window) || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return () => {};
  }
  plot.dataset.chartGrowth = "pending";
  const viewport = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio < .25) return;
    plot.dataset.chartGrowth = "playing";
    viewport.disconnect();
  }, { threshold: .25 });

  function finish(event) {
    if (event.animationName === "chart-grow") delete plot.dataset.chartGrowth;
  }
  plot.addEventListener("animationend", finish);
  plot.addEventListener("animationcancel", finish);
  viewport.observe(plot);
  return () => {
    viewport.disconnect();
    plot.removeEventListener("animationend", finish);
    plot.removeEventListener("animationcancel", finish);
  };
}

function compressionSeries(backbone, metric) {
  const rows = doveResults[backbone];
  const vanillaVal = rows.find(r => r[0] === "Vanilla")[metric.index];
  return methodPalette.map(([name, color, shape, dash]) => {
    const r1 = rows.find(r => r[0] === name && r[1] === "1%")[metric.index];
    const r05 = rows.find(r => r[0] === name && r[1] === "0.5%")[metric.index];
    return [name, color, shape, dash, [
      ["1× (100%)", 0, vanillaVal],
      ["100× (1%)", 1, r1],
      ["200× (0.5%)", 2, r05],
    ]];
  });
}

function drawCompressionGraph(container, { backbone, metric, series }) {
  const tooltip = document.createElement("div");
  tooltip.className = "chart-line-tooltip chart-scatter-tooltip";
  const clipId = container.parentElement.id + "-curve-clip";
  let drawnWidth = 0;

  const flatPoints = series.flatMap(([name, color, shape, , pts]) =>
    pts.map(([stage, step, val]) => ({ name, color, shape, stage, step, val }))
  );
  const allVals = flatPoints.map(p => p.val);
  const isPct = metric.key === "Rel. Acc.";
  const ymin = isPct ? 60 : Math.floor((Math.min(...allVals) - 4) / 5) * 5;
  const ymax = isPct ? 102 : Math.ceil((Math.max(...allVals) + 3) / 5) * 5;
  const yStep = isPct ? 10 : (ymax - ymin > 35 ? 10 : 5);
  const yticks = [];
  for (let v = Math.ceil(ymin / yStep) * yStep; v <= (isPct ? 100 : ymax); v += yStep) yticks.push(v);

  function draw() {
    const width = Math.round(container.clientWidth);
    if (!width || width === drawnWidth) return;
    if (drawnWidth && container.dataset.chartGrowth === "playing") delete container.dataset.chartGrowth;
    drawnWidth = width;
    const height = width < 460 ? 290 : 380;
    const left = 58, right = width - 22, top = 24, bottom = height - 48;
    const x = step => left + (step / 2) * (right - left);
    const y = val => bottom - ((val - ymin) / (ymax - ymin)) * (bottom - top);

    const grid = yticks.map(v =>
      `<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#e9e9e9"/>
       <text x="${left - 9}" y="${y(v) + 4}" text-anchor="end">${isPct ? v + "%" : v}</text>`
    ).join("");

    const xLabels = [["1× (Vanilla)", 0], ["100× (1% budget)", 1], ["200× (0.5% budget)", 2]];
    const xticks = xLabels.map(([lbl, step]) =>
      `<line x1="${x(step)}" x2="${x(step)}" y1="${top}" y2="${bottom}" stroke="#f3f3f3"/>
       <text x="${x(step)}" y="${bottom + 20}" text-anchor="${step === 0 ? "start" : step === 2 ? "end" : "middle"}">${lbl}</text>`
    ).join("");

    const guideLines = series.map(([name, color, , dash, pts]) =>
      `<polyline points="${pts.map(([, step, val]) => `${x(step)},${y(val)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="${name === "DOVE" ? 2.8 : 1.75}" stroke-linecap="round" stroke-linejoin="round" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`
    ).join("");

    const dovePts = series[0][4];
    const annotations = [
      `<text x="${x(1)}" y="${y(dovePts[1][2]) - 11}" text-anchor="middle" fill="${blue}" font-weight="650">${metric.format(dovePts[1][2])}</text>`,
      `<text x="${x(2) - 4}" y="${y(dovePts[2][2]) - 11}" text-anchor="end" fill="${blue}" font-weight="650">${metric.format(dovePts[2][2])}</text>`,
    ].join("");

    const marks = flatPoints.map((pt, idx) => {
      if (pt.step === 0 && pt.name !== "DOVE") return "";
      const label = `${pt.step === 0 ? "Vanilla" : pt.name} at ${pt.stage}: ${metric.format(pt.val)}`;
      const r = pt.name === "DOVE" ? 5.6 : 4.4;
      const color = pt.step === 0 ? "#626262" : pt.color;
      return `<g class="chart-point chart-series-point" data-point="${idx}" transform="translate(${x(pt.step)} ${y(pt.val)})" tabindex="0" aria-label="${label}">${chartMarker(pt.step === 0 ? "diamond" : pt.shape, r, color)}</g>`;
    }).join("");

    const axes = `<path d="M${left} ${top}V${bottom}H${right}" fill="none" stroke="#888"/>
      <text transform="translate(14 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">${metric.key}${isPct ? " (%)" : ""}</text>`;
    const clip = `<defs><clipPath id="${clipId}"><rect class="curve-clip" width="${width}" height="${height}"/></clipPath></defs>`;

    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${backbone} ${metric.key} under extreme compression" fill="#555" font-family="inherit" font-size="12">
      <title>${backbone} ${metric.key} under extreme video-token compression</title>${clip}${grid}${xticks}${axes}
      <g clip-path="url(#${clipId})">${guideLines}${marks}${annotations}</g>
      <text x="${(left + right) / 2}" y="${height - 6}" text-anchor="middle">Visual-token compression factor</text>
    </svg>`;
    tooltip.hidden = true;
    container.append(tooltip);

    const svg = container.firstElementChild;
    const dots = [...svg.querySelectorAll("[data-point]")];
    let active;
    function showPoint(dot) {
      if (active === dot) return;
      if (active) active.removeAttribute("data-active");
      active = dot;
      tooltip.hidden = !dot;
      if (!dot) return;
      dot.setAttribute("data-active", "");
      const pt = flatPoints[Number(dot.dataset.point)];
      tooltip.textContent = `${pt.step === 0 ? "Vanilla" : pt.name} (${pt.stage})\n${metric.key}: ${metric.format(pt.val)}`;
      const cx = x(pt.step), cy = y(pt.val);
      const tLeft = Math.max(6, Math.min(width - tooltip.offsetWidth - 6, cx - tooltip.offsetWidth / 2));
      tooltip.style.left = `${tLeft}px`;
      tooltip.style.top = `${cy >= tooltip.offsetHeight + 12 ? cy - tooltip.offsetHeight - 10 : cy + 12}px`;
    }
    function pointAt(event) {
      const bounds = svg.getBoundingClientRect();
      const px = (event.clientX - bounds.left) * width / bounds.width;
      const py = (event.clientY - bounds.top) * height / bounds.height;
      let closest, dist = 16;
      dots.forEach(dot => {
        const pt = flatPoints[Number(dot.dataset.point)];
        const d = Math.hypot(x(pt.step) - px, y(pt.val) - py);
        if (d < dist) { dist = d; closest = dot; }
      });
      showPoint(closest);
    }
    svg.addEventListener("pointermove", pointAt);
    svg.addEventListener("click", pointAt);
    svg.addEventListener("pointerleave", () => showPoint(svg.querySelector("[data-point]:focus") || undefined));
    svg.addEventListener("focusin", ev => showPoint(ev.target.closest("[data-point]") || undefined));
    svg.addEventListener("focusout", () => showPoint(undefined));
    svg.addEventListener("keydown", ev => { if (ev.key === "Escape") showPoint(undefined); });
  }

  draw();
  const resize = new ResizeObserver(draw);
  resize.observe(container);
  const stopGrowth = watchChartGrowth(container);
  return () => { resize.disconnect(); stopGrowth?.(); };
}

function drawEfficiencyScatter(container) {
  const tooltip = document.createElement("div");
  tooltip.className = "chart-line-tooltip chart-scatter-tooltip";
  const clipId = container.parentElement.id + "-eff-clip";
  let drawnWidth = 0;

  const points = [
    { row: efficiencyRows[0], color: blue, shape: "circle", dx: 10, dy: -8, anchor: "start" },
    { row: efficiencyRows[1], color: "#8754c4", shape: "diamond", dx: 10, dy: 14, anchor: "start" },
    { row: efficiencyRows[2], color: teal, shape: "square", dx: 10, dy: 4, anchor: "start" },
    { row: efficiencyRows[3], color: "#626262", shape: "triangle", dx: -10, dy: 14, anchor: "end" },
  ];

  function draw() {
    const width = Math.round(container.clientWidth);
    if (!width || width === drawnWidth) return;
    drawnWidth = width;
    const height = width < 460 ? 290 : 370;
    const left = 58, right = width - 22, top = 24, bottom = height - 48;
    const xmin = 0, xmax = 540, ymin = 78, ymax = 103;
    const x = ms => left + ((ms - xmin) / (xmax - xmin)) * (right - left);
    const y = acc => bottom - ((acc - ymin) / (ymax - ymin)) * (bottom - top);

    const grid = [80, 85, 90, 95, 100].map(v =>
      `<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#e9e9e9"/>
       <text x="${left - 9}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`
    ).join("");
    const xticks = [0, 100, 200, 300, 400, 500].map(v =>
      `<text x="${x(v)}" y="${bottom + 20}" text-anchor="middle">${v}</text>`
    ).join("");

    const marks = points.map((pt, idx) => {
      const [name, ratio, , , , , prefill, speedup, , , , relAcc] = pt.row;
      const cx = x(prefill), cy = y(relAcc);
      const label = `${name} (${ratio}): ${formatPct(relAcc)} relative accuracy, ${formatMs(prefill)} prefilling (${speedup})`;
      return `<g class="chart-point chart-series-point" data-point="${idx}" transform="translate(${cx} ${cy})" tabindex="0" aria-label="${label}">
        ${chartMarker(pt.shape, name === "DOVE" ? 6.5 : 5.2, pt.color)}
      </g>
      <text x="${cx + pt.dx}" y="${cy + pt.dy}" text-anchor="${pt.anchor}" fill="${name === "DOVE" ? blue : "#444"}" font-weight="${name === "DOVE" ? "650" : "500"}">${name} (${ratio})</text>`;
    }).join("");

    const axes = `<path d="M${left} ${top}V${bottom}H${right}" fill="none" stroke="#888"/>
      <text transform="translate(14 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">Relative accuracy (%)</text>`;
    const clip = `<defs><clipPath id="${clipId}"><rect class="curve-clip" width="${width}" height="${height}"/></clipPath></defs>`;

    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Quality versus prefilling latency on LLaVA-OneVision" fill="#555" font-family="inherit" font-size="12">
      <title>Relative accuracy versus total prefilling time on LLaVA-OneVision (VideoMME)</title>${clip}${grid}${xticks}${axes}
      <g clip-path="url(#${clipId})">${marks}</g>
      <text x="${(left + right) / 2}" y="${height - 6}" text-anchor="middle">Total prefilling time (ms) — lower is faster</text>
    </svg>`;
    tooltip.hidden = true;
    container.append(tooltip);

    const svg = container.firstElementChild;
    const dots = [...svg.querySelectorAll("[data-point]")];
    let active;
    function showPoint(dot) {
      if (active === dot) return;
      if (active) active.removeAttribute("data-active");
      active = dot;
      tooltip.hidden = !dot;
      if (!dot) return;
      dot.setAttribute("data-active", "");
      const [name, ratio, tflops, , comp, llm, prefill, sp, ttft, tsp, avg, rel] = points[Number(dot.dataset.point)].row;
      tooltip.textContent = `${name} (${ratio})\nRel. Acc.: ${formatPct(rel)} (Avg ${formatScore(avg)})\nPrefilling: ${formatMs(prefill)} (${sp})\nTTFT: ${formatMs(ttft)} (${tsp}) · ${tflops} TFLOPs${comp === null ? "" : `\nComp ${comp} ms + LLM ${llm} ms`}`;
      const cx = x(prefill), cy = y(rel);
      const tLeft = Math.max(6, Math.min(width - tooltip.offsetWidth - 6, cx - tooltip.offsetWidth / 2));
      tooltip.style.left = `${tLeft}px`;
      tooltip.style.top = `${cy >= tooltip.offsetHeight + 12 ? cy - tooltip.offsetHeight - 10 : cy + 12}px`;
    }
    function pointAt(event) {
      const bounds = svg.getBoundingClientRect();
      const px = (event.clientX - bounds.left) * width / bounds.width;
      const py = (event.clientY - bounds.top) * height / bounds.height;
      let closest, dist = 18;
      dots.forEach(dot => {
        const [, , , , , , prefill, , , , , rel] = points[Number(dot.dataset.point)].row;
        const d = Math.hypot(x(prefill) - px, y(rel) - py);
        if (d < dist) { dist = d; closest = dot; }
      });
      showPoint(closest);
    }
    svg.addEventListener("pointermove", pointAt);
    svg.addEventListener("click", pointAt);
    svg.addEventListener("pointerleave", () => showPoint(svg.querySelector("[data-point]:focus") || undefined));
    svg.addEventListener("focusin", ev => showPoint(ev.target.closest("[data-point]") || undefined));
    svg.addEventListener("focusout", () => showPoint(undefined));
    svg.addEventListener("keydown", ev => { if (ev.key === "Escape") showPoint(undefined); });
  }

  draw();
  const resize = new ResizeObserver(draw);
  resize.observe(container);
  const stopGrowth = watchChartGrowth(container);
  return () => { resize.disconnect(); stopGrowth?.(); };
}

function benchmarkTable() {
  const columns = ["Method", "R", "Short", "Med", "Long", "Overall", "Subset", "Total", "LongVideoBench", "MVBench", "Avg.", "Rel. Acc."];
  return `<h3 class="result-table-title" id="benchmark-table-title">Full benchmark results across three Video LLMs</h3>
    <div class="table-scroll benchmark-scroll" tabindex="0" role="region" aria-labelledby="benchmark-table-title">
      <table class="result-table benchmark-table" aria-labelledby="benchmark-table-title">
        <colgroup><col><col></colgroup><colgroup span="4"></colgroup><colgroup span="2"></colgroup><colgroup span="2"></colgroup><colgroup class="result-timing" span="2"></colgroup>
        <thead>
          <tr class="result-column-groups">
            <td aria-hidden="true" colspan="2"></td>
            <th scope="colgroup" colspan="4">VideoMME</th>
            <th scope="colgroup" colspan="2">EgoSchema</th>
            <td aria-hidden="true" colspan="2"></td>
            <th scope="colgroup" colspan="2">Summary</th>
          </tr>
          <tr>${columns.map(label => `<th scope="col">${label}</th>`).join("")}</tr>
        </thead>
        ${backboneOrder.map(backbone => {
          const rows = doveResults[backbone];
          const bestByRatio = {};
          for (const ratio of ["1%", "0.5%"]) {
            const grp = rows.filter(r => r[1] === ratio);
            bestByRatio[ratio] = Array.from({ length: 10 }, (_, idx) => Math.max(...grp.map(r => r[idx + 2])));
          }
          return `<tbody><tr class="benchmark-group"><th scope="rowgroup" colspan="12"><span>${backbone}</span></th></tr>${rows.map(row => {
            const [method, ratio, ...vals] = row;
            const isCompressed = ratio !== "100%";
            const best = bestByRatio[ratio];
            const methodHtml = method === "DOVE" ? "<strong>DOVE (Ours)</strong>" : method;
            return `<tr>
              <th scope="row">${methodHtml}</th>
              <td><span class="result-budget" data-budget="${ratio}">${ratio}</span></td>
              ${vals.map((v, idx) => {
                const txt = idx === 9 ? formatPct(v) : formatScore(v);
                return `<td>${isCompressed && v === best[idx] ? `<strong>${txt}</strong>` : txt}</td>`;
              }).join("")}
            </tr>`;
          }).join("")}</tbody>`;
        }).join("")}
      </table>
    </div>
    <p class="chart-note">Best compressed-model result within each retention-ratio group is shown in bold. Average score is computed over VideoMME Overall, EgoSchema Total, LongVideoBench, and MVBench.</p>`;
}

const panels = {
  motivation: ["Evidence volume vs. Top-K", "Selection objectives"],
  results: ["Compression curve", "Benchmark scores", "Quality vs. efficiency", "Table"],
};

function chartFilter(name, label, values, selected) {
  const buttons = values.map(value => `<button type="button" data-filter="${name}" value="${value}" aria-pressed="${value === selected}">${value}</button>`).join("");
  return `<div class="chart-filter" role="group" aria-label="${label}">${buttons}</div>`;
}

function setupCharts(group) {
  const key = group.dataset.chartGroup;
  const names = panels[key];
  group.innerHTML = `<div class="chart-switch" role="tablist" aria-label="${group.getAttribute("aria-label")}">${names.map((name, index) =>
    `<button id="${key}-tab-${index}" type="button" role="tab" aria-controls="${key}-chart">${name}</button>`).join("")}</div><div class="chart-card" id="${key}-chart" role="tabpanel" tabindex="0"></div>`;
  const tabs = [...group.querySelectorAll('[role="tab"]')];
  const panel = group.querySelector('[role="tabpanel"]');
  let selected = 0;
  let backbone = "LLaVA-OneVision";
  let budget = "1%";
  let metricKey = "Rel. Acc.";
  let ablMetricKey = "Rel. Acc.";
  let cleanGraph = () => {};

  function render() {
    cleanGraph();
    cleanGraph = () => {};
    for (const [index, tab] of tabs.entries()) {
      tab.setAttribute("aria-selected", String(index === selected));
      tab.tabIndex = index === selected ? 0 : -1;
    }
    panel.setAttribute("aria-labelledby", tabs[selected].id);

    if (key === "motivation") {
      const m = ablationMetrics.find(x => x.key === ablMetricKey) || ablationMetrics[0];
      const controls = '<div class="chart-controls">' +
        chartFilter("ablMetric", "Metric", ablationMetrics.map(x => x.key), m.key) +
        "</div>";
      if (selected === 0) {
        panel.innerHTML = card(
          "D-optimal evidence volume vs. scalar Mass Top-K",
          "LLaVA-OneVision at 1% layer-averaged retention (Table 3). All variants share the same scalar evidence mass.",
          controls
        ) +
          legend([["DOVE (full)", blue], ["Ablated variants & Mass Top-K", gray]]) +
          bars(evidenceAblation.map(r => [r[0], r[m.index], r[0].startsWith("DOVE") ? blue : gray]), { max: m.max, ticks: m.ticks, format: m.format }) +
          '<p class="chart-note">Replacing the D-optimal objective with Mass Top-K drops relative accuracy from 86.8% to 82.9% (-3.9 points), confirming that joint evidence coverage matters far beyond scalar importance scores.</p>';
      } else {
        panel.innerHTML = card(
          "Alternative anchor-selection objectives",
          "LLaVA-OneVision at 1% retention under the identical DOVE evidence geometry, candidate pool, and readout (Table 4).",
          controls
        ) +
          legend([["Regularized D-optimal (Ours)", blue], ["Alternative subset selectors", gray]]) +
          bars(objectiveAblation.map(r => [r[0], r[m.index], r[0].startsWith("Regularized") ? blue : gray]), { max: m.max, ticks: m.ticks, format: m.format }) +
          '<p class="chart-note">Under the exact same evidence geometry, ridge-regularized D-optimal selection outperforms FPS, Farthest-first, and k-DPP MAP on all four benchmarks.</p>';
      }
      const barPlot = panel.querySelector(".chart-bars");
      if (barPlot) cleanGraph = watchChartGrowth(barPlot);
      bindFilters();
      return;
    }

    if (selected === 3) {
      panel.innerHTML = benchmarkTable();
      return;
    }

    if (selected === 2) {
      panel.innerHTML = card(
        "Quality–efficiency trade-off on LLaVA-OneVision",
        "VideoMME end-to-end prefilling time vs. relative accuracy across operating points (Table 5)."
      ) +
        legend([["DOVE (1%)", blue], ["FlashVID (2%)", teal], ["FastV (2%)", "#8754c4"], ["Vanilla (100%)", "#626262"]]) +
        '<div class="chart-line"></div>' +
        '<p class="chart-note">DOVE at 1% retention achieves higher accuracy (86.8% relative accuracy) than both FastV (82.7%) and FlashVID (85.4%) at 2% retention, while cutting total prefilling time by 9.3× (496.3 ms → 53.3 ms).</p>';
      cleanGraph = drawEfficiencyScatter(panel.querySelector(".chart-line"));
      return;
    }

    const m = benchmarkMetrics.find(x => x.key === metricKey) || benchmarkMetrics[0];
    if (selected === 0) {
      const controls = '<div class="chart-controls">' +
        chartFilter("backbone", "Backbone", backboneOrder, backbone) +
        chartFilter("metric", "Metric", benchmarkMetrics.map(x => x.key), m.key) +
        "</div>";
      const series = compressionSeries(backbone, m);
      panel.innerHTML = card(
        `${m.key} under extreme compression on ${backbone}`,
        "Layer-averaged visual-token retention from 100% (1×) to 1% (100×) and 0.5% (200×).",
        controls
      ) +
        seriesLegend(series) +
        '<div class="chart-line"></div>' +
        '<p class="chart-note">Hover or focus any data point to inspect exact benchmark values. All methods share identical frame sampling, prompts, answer parsers, and strict token budgets.</p>';
      cleanGraph = drawCompressionGraph(panel.querySelector(".chart-line"), { backbone, metric: m, series });
      bindFilters();
      return;
    }

    // Tab 1: Benchmark bar comparison
    const controls = '<div class="chart-controls">' +
      chartFilter("backbone", "Backbone", backboneOrder, backbone) +
      chartFilter("budget", "Retention ratio", ["1%", "0.5%"], budget) +
      chartFilter("metric", "Metric", benchmarkMetrics.map(x => x.key), m.key) +
      "</div>";
    const rows = doveResults[backbone].filter(r => r[1] === "100%" || r[1] === budget);
    const barRows = rows.map(r => [
      r[0] === "Vanilla" ? "Vanilla (100%)" : `${r[0]} (${r[1]})`,
      r[m.index],
      r[0] === "DOVE" ? (budget === "1%" ? blue : teal) : gray,
    ]);
    panel.innerHTML = card(
      `${backbone} · ${m.key} at ${budget} retention`,
      "Comparison against training-free visual-token compression baselines under strict token budgets.",
      controls
    ) +
      legend([[`DOVE (${budget})`, budget === "1%" ? blue : teal], ["Vanilla and baselines", gray]]) +
      bars(barRows, { max: m.max, ticks: m.ticks, format: m.format }) +
      '<p class="chart-note">LLaVA-OneVision and Qwen3-VL uniformly sample 32 frames; LLaVA-Video samples 64 frames.</p>';
    const barPlot = panel.querySelector(".chart-bars");
    if (barPlot) cleanGraph = watchChartGrowth(barPlot);
    bindFilters();
  }

  function bindFilters() {
    for (const button of panel.querySelectorAll("[data-filter]")) {
      button.addEventListener("click", () => {
        if (button.getAttribute("aria-pressed") === "true") return;
        const filter = button.dataset.filter;
        if (filter === "backbone") backbone = button.value;
        else if (filter === "budget") budget = button.value;
        else if (filter === "metric") metricKey = button.value;
        else if (filter === "ablMetric") ablMetricKey = button.value;
        render();
        panel.querySelector(`[data-filter="${filter}"][aria-pressed="true"]`)?.focus({ preventScroll: true });
      });
    }
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => {
      if (index === selected) return;
      selected = index;
      render();
    });
    tab.addEventListener("keydown", event => {
      const target = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      tabs[target].click();
      tabs[target].focus();
    });
  });

  render();
}

for (const group of document.querySelectorAll("[data-chart-group]")) setupCharts(group);
