"use strict";

/* Image compression page. Every forward pass, gradient step, save, and load
 * runs in C (webapp/inr.wasm); this script only schedules work and paints.
 *
 * Training uses the full-precision network (LIVE). After training, the page
 * saves it at the chosen precision and shows the network loaded back from
 * that file (STORED): exactly what someone who downloads the file decodes. */
(() => {
  const LIVE = 0;
  const STORED = 1;
  const MODEL_PATH = "/image.model";
  const HELD_OUT_COLOR = [139, 53, 45];
  const CHECKPOINTS = {
    1000: [0, 100, 300, 1000],
    3000: [0, 200, 1000, 3000],
    10000: [0, 500, 3000, 10000],
  };
  /* Keep each animation frame responsive, whatever the network size. */
  const FRAME_BUDGET_MS = 12;
  const SKIP_BUDGET_MS = 40;

  const $ = (selector) => document.querySelector(selector);
  const elements = {
    runtime: $("#runtime-status"),
    networkStatus: $("#network-status"),
    form: $("#inr-options"),
    presets: Array.from(document.querySelectorAll("[data-preset]")),
    presetGroups: Array.from(document.querySelectorAll(".presets[data-side]")),
    size: $("#size"),
    pixelCount: $("#pixel-count"),
    missingTrain: $("#missing-train"),
    missingHidden: $("#missing-hidden"),
    curve: $("#curve"),
    curveLegend: $("#curve-legend"),
    curveTooltip: $("#curve-tooltip"),
    curveSummary: $("#curve-summary"),
    logScale: $("#log-scale"),
    frequencies: $("#frequencies"),
    frequenciesValue: $("#frequencies-value"),
    hidden1: $("#hidden1"),
    hidden1Value: $("#hidden1-value"),
    hidden2: $("#hidden2"),
    hidden2Value: $("#hidden2-value"),
    precision: $("#precision"),
    epochs: $("#epochs"),
    missing: $("#missing"),
    budget: $("#budget"),
    shape: $("#shape"),
    train: $("#train-button"),
    skip: $("#skip-button"),
    status: $("#status"),
    epochLabel: $("#epoch-label"),
    progress: $("#progress"),
    parameters: $("#parameter-count"),
    modelBytes: $("#model-bytes"),
    ratio: $("#ratio"),
    mse: $("#mse"),
    mseNote: $("#mse-note"),
    heldOutMse: $("#held-out-mse"),
    target: $("#target-canvas"),
    targetCaption: $("#target-caption"),
    output: $("#output-canvas"),
    outputCaption: $("#output-caption"),
    fileCanvas: $("#file-canvas"),
    fileCaption: $("#file-caption"),
    trio: $(".image-trio"),
    probe: $("#probe"),
    checkpoints: $("#checkpoints"),
    hex: $("#hex-dump"),
    download: $("#download-button"),
    verify: $("#verify-status"),
    startupError: $("#startup-error"),
    imageFile: $("#image-file"),
    imageName: $("#image-name"),
    shapeButton: $("#shape-button"),
  };
  const knobs = [
    elements.frequencies,
    elements.hidden1,
    elements.hidden2,
    elements.epochs,
    elements.missing,
  ];

  let wasm;
  let side = 32;
  let pixels = 1024;
  let running = false;
  let finishNow = false;
  let modelBytes = null;
  let customName = null;
  let customBlob = null;
  let shapeName = "heart";
  let trainingSeconds = 0;

  const format = new Intl.NumberFormat("en-US");
  const bits = () => Number(elements.precision.value);
  const totalEpochs = () => wasm._inr_web_total_epochs();
  const trained = () => wasm._inr_web_epoch() === totalEpochs() && totalEpochs() > 0;
  const shown = () => (wasm._inr_web_has_file() ? STORED : LIVE);

  function setStatus(text) {
    elements.status.textContent = text;
  }

  function paint(canvas, valueAt, width, height, colorAt) {
    const context = canvas.getContext("2d");
    const frame = context.createImageData(width, height);
    for (let index = 0; index < width * height; index += 1) {
      const color = colorAt?.(index);
      const level = Math.round(255 * Math.min(1, Math.max(0, valueAt(index))));
      const [red, green, blue] = color ?? [level, level, level];
      frame.data.set([red, green, blue, 255], index * 4);
    }
    context.putImageData(frame, 0, 0);
  }

  function paintTarget() {
    const heldOut = elements.missing.checked;
    paint(
      elements.target,
      (index) => wasm._inr_web_target(index),
      side,
      side,
      heldOut ? (index) => (wasm._inr_web_is_held_out(index) ? HELD_OUT_COLOR : null) : null,
    );
    const training = wasm._inr_web_training_samples();
    elements.targetCaption.textContent = heldOut
      ? `trains on ${format.format(training)}, ${format.format(pixels - training)} hidden (red)`
      : `${customName ? "your image, " : ""}${format.format(pixels)} pixels`;
    elements.target.setAttribute(
      "aria-label",
      customName
        ? `Your image, ${customName}, at ${side} by ${side}`
        : `Original ${side} by ${side} ${shapeName}`,
    );
  }

  function paintOutput(canvas = elements.output, source = LIVE) {
    paint(canvas, (index) => wasm._inr_web_pixel(source, index), side, side);
  }

  function paintFile() {
    if (wasm._inr_web_has_file()) {
      paintOutput(elements.fileCanvas, STORED);
    } else {
      elements.fileCanvas.getContext("2d").clearRect(0, 0, side, side);
    }
  }

  function shapeText() {
    const layers = wasm._inr_web_num_layers();
    return Array.from({ length: layers }, (_, layer) => wasm._inr_web_layer_size(layer)).join(" → ");
  }

  function precisionName(value = bits()) {
    if (value === 64) return "64-bit doubles";
    if (value === 32) return "32-bit floats";
    return `${value}-bit integers`;
  }

  function sizeComparison(bytes) {
    if (bytes < pixels) return `${(pixels / bytes).toFixed(2)} : 1`;
    return `${(bytes / pixels).toFixed(2)}× larger`;
  }

  /* What the file will cost, before and after training. */
  function showBudget() {
    const parameters = wasm._inr_web_parameters();
    const bytes = wasm._inr_web_file_bytes(bits());
    const overhead = bytes - Math.ceil((parameters * bits()) / 8);
    elements.parameters.textContent = format.format(parameters);
    elements.modelBytes.textContent = format.format(bytes);
    elements.ratio.textContent = sizeComparison(bytes);
    elements.ratio.classList.toggle("is-error", bytes >= pixels);
    const verdict =
      bytes < pixels
        ? `${(pixels / bytes).toFixed(2)}× smaller than the ${format.format(pixels)}-byte image.`
        : `${(bytes / pixels).toFixed(2)}× larger than the ${format.format(pixels)}-byte image: this is no longer compression.`;
    elements.budget.textContent =
      `${format.format(parameters)} parameters × ${bits()} bits + ${format.format(overhead)} bytes of header` +
      `${bits() <= 16 ? " and scales" : ""} = ${format.format(bytes)} bytes. ${verdict}`;
    elements.budget.classList.toggle("is-over", bytes >= pixels);
  }

  /* Did rounding the weights visibly hurt? Ignore changes too small to see. */
  function roundingHurt(trainedMse, fileMse) {
    return fileMse > trainedMse * 1.5 && fileMse - trainedMse > 0.0005;
  }

  function showMetrics() {
    const epoch = wasm._inr_web_epoch();
    const total = totalEpochs();
    const source = shown();
    elements.progress.max = total;
    elements.progress.value = epoch;
    elements.epochLabel.textContent = `Epoch ${format.format(epoch)} / ${format.format(total)}`;
    elements.mse.textContent = wasm._inr_web_mse(source, 0).toFixed(5);
    elements.mseNote.textContent =
      source === STORED && bits() !== 64 ? `trained ${wasm._inr_web_mse(LIVE, 0).toFixed(5)}` : "";
    elements.heldOutMse.textContent = elements.missing.checked
      ? wasm._inr_web_mse(source, 1).toFixed(5)
      : "—";
    const liveMse = wasm._inr_web_mse(LIVE, 0);
    elements.outputCaption.textContent = `in memory, 64-bit doubles · MSE ${liveMse.toFixed(5)}`;
    if (source === STORED) {
      const fileMse = wasm._inr_web_mse(STORED, 0);
      elements.fileCaption.textContent =
        `${precisionName()}, ${format.format(modelBytes.length)} bytes · MSE ${fileMse.toFixed(5)}`;
      elements.trio.classList.toggle("is-rounded", roundingHurt(liveMse, fileMse));
    } else {
      elements.fileCaption.textContent = "written when training ends";
      elements.trio.classList.remove("is-rounded");
    }
  }

  function buildCheckpoints() {
    elements.checkpoints.replaceChildren(
      ...CHECKPOINTS[totalEpochs()].map((epoch) => {
        const figure = document.createElement("figure");
        const canvas = document.createElement("canvas");
        canvas.className = "pixel-canvas";
        canvas.width = side;
        canvas.height = side;
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", `Decoded image at epoch ${epoch}`);
        const caption = document.createElement("figcaption");
        const title = document.createElement("strong");
        title.textContent = `Epoch ${format.format(epoch)}`;
        const detail = document.createElement("span");
        detail.textContent = "—";
        caption.append(title, detail);
        figure.dataset.epoch = String(epoch);
        figure.append(canvas, caption);
        return figure;
      }),
    );
  }

  function recordCheckpoint() {
    const epoch = wasm._inr_web_epoch();
    const figure = elements.checkpoints.querySelector(`[data-epoch="${epoch}"]`);
    if (!figure) return;
    paintOutput(figure.querySelector("canvas"), LIVE);
    const heldOut = elements.missing.checked ? ` · unseen ${wasm._inr_web_mse(LIVE, 1).toFixed(4)}` : "";
    figure.querySelector("span").textContent = `MSE ${wasm._inr_web_mse(LIVE, 0).toFixed(4)}${heldOut}`;
    figure.classList.add("is-recorded");
  }

  function clearFile() {
    modelBytes = null;
    elements.download.disabled = true;
    elements.hex.textContent = "Train the network to write its file.";
    elements.verify.textContent = "";
    elements.fileCanvas.getContext("2d").clearRect(0, 0, side, side);
  }

  function readKnobs() {
    elements.frequenciesValue.textContent = elements.frequencies.value;
    elements.hidden1Value.textContent = elements.hidden1.value;
    elements.hidden2Value.textContent = elements.hidden2.value;
    const current = [
      elements.frequencies.value,
      elements.hidden1.value,
      elements.hidden2.value,
      elements.precision.value,
      elements.epochs.value,
    ].join(",");
    for (const button of elements.presets) {
      button.setAttribute("aria-pressed", String(button.dataset.preset === current));
    }
    for (const group of elements.presetGroups) {
      group.hidden = group.dataset.side !== elements.size.value;
    }
  }

  /* Fresh weights for the selected network, shown at epoch 0. */
  function startModel() {
    readKnobs();
    const status = wasm._inr_web_start(
      Number(elements.size.value),
      Number(elements.frequencies.value),
      Number(elements.hidden1.value),
      Number(elements.hidden2.value),
      elements.missing.checked ? 1 : 0,
      Number(elements.epochs.value),
    );
    if (status !== 0) throw new Error("The C runtime could not create the network.");
    side = wasm._inr_web_side();
    pixels = side * side;
    for (const canvas of [elements.target, elements.output, elements.fileCanvas]) {
      canvas.width = side;
      canvas.height = side;
    }
    const heldOutCount = elements.missing.checked
      ? pixels - wasm._inr_web_training_samples()
      : Math.round(0.3 * pixels);
    elements.pixelCount.textContent = format.format(pixels);
    elements.missingTrain.textContent = format.format(pixels - heldOutCount);
    elements.missingHidden.textContent = format.format(heldOutCount);
    const shape = shapeText();
    elements.shape.textContent = shape;
    elements.networkStatus.textContent = shape;
    buildCheckpoints();
    clearFile();
    showBudget();
    paintTarget();
    paintOutput();
    showMetrics();
    resetCurve();
    recordCheckpoint();
  }

  function hexDump(bytes) {
    const lines = [];
    for (let offset = 0; offset < bytes.length; offset += 16) {
      const row = Array.from(bytes.subarray(offset, offset + 16), (byte) => byte.toString(16).padStart(2, "0"));
      lines.push(`${offset.toString(16).padStart(4, "0")}  ${row.join(" ")}`);
    }
    return lines.join("\n");
  }

  /* Save at the chosen precision, then show what the file decodes to. */
  function writeFile() {
    if (wasm.ccall("inr_web_save", "number", ["string", "number"], [MODEL_PATH, bits()]) !== 0) {
      clearFile();
      elements.verify.textContent = "The C runtime could not write and reload the model file.";
      return;
    }
    modelBytes = wasm.FS.readFile(MODEL_PATH);
    elements.hex.textContent = hexDump(modelBytes);
    elements.download.disabled = false;
    showBudget();
    paintOutput();
    paintFile();
    renderCurve();
    showMetrics();
    const layers = wasm._inr_web_num_layers();
    const header = 12 + 4 * layers + (bits() === 64 ? 0 : 4);
    const layout =
      bits() === 64
        ? `The first ${header} bytes are the header: magic, version, layer count and layer sizes. The rest are ${format.format(wasm._inr_web_parameters())} doubles.`
        : bits() === 32
          ? `The first ${header} bytes are the header: magic, version, layer count, layer sizes and precision. The rest are floats.`
          : `The first ${header} bytes are the header: magic, version, layer count, layer sizes and precision. Then come ${2 * (layers - 1)} float scales, one per weight matrix and bias vector, and every parameter as a packed ${bits()}-bit integer.`;
    const difference = wasm._inr_web_file_difference();
    const rounding =
      difference === 0
        ? "decodes every pixel exactly as trained."
        : `differs from the trained network by up to ${difference.toFixed(3)} in brightness (0 to 1).`;
    elements.verify.textContent = `Loaded back from these ${format.format(modelBytes.length)} bytes, the network ${rounding} ${layout}`;
  }

  /* Error curve: MSE of the trained network against epoch, as SVG.
   * Lines and dots carry the series color; text keeps the page's text colors. */
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SERIES = [
    { key: "all", name: "All pixels", short: "all", color: "#257de0" },
    { key: "unseen", name: "Unseen pixels", short: "unseen", color: "#f47230" },
  ];
  const CURVE_MARGIN = { top: 10, right: 104, bottom: 22, left: 50 };
  const curve = { points: [], focus: -1 };

  function resetCurve() {
    curve.points = [];
    curve.focus = -1;
    recordCurve();
    renderCurve();
  }

  function recordCurve() {
    const point = {
      epoch: wasm._inr_web_epoch(),
      all: wasm._inr_web_mse(LIVE, 0),
      unseen: elements.missing.checked ? wasm._inr_web_mse(LIVE, 1) : null,
    };
    const last = curve.points.at(-1);
    if (last && last.epoch === point.epoch) curve.points[curve.points.length - 1] = point;
    else curve.points.push(point);
  }

  function svgElement(name, attributes, parent) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  }

  function niceStep(span, count) {
    const raw = span / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    const unit = raw / power;
    return (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10) * power;
  }

  function formatMse(value) {
    return Number(value.toPrecision(value >= 0.001 ? 3 : 2)).toString();
  }

  function activeSeries() {
    return SERIES.filter((series) => curve.points.some((point) => point[series.key] !== null));
  }

  function savedFileMse() {
    return wasm._inr_web_has_file() ? wasm._inr_web_mse(STORED, 0) : null;
  }

  /* Pixel geometry for the current size, data, and scale choice. */
  function curveGeometry() {
    const width = Math.max(240, elements.curve.clientWidth);
    const height = Math.max(160, elements.curve.clientHeight);
    const plot = {
      left: CURVE_MARGIN.left,
      right: width - CURVE_MARGIN.right,
      top: CURVE_MARGIN.top,
      bottom: height - CURVE_MARGIN.bottom,
    };
    const values = curve.points.flatMap((point) =>
      activeSeries().map((series) => point[series.key]),
    );
    const saved = savedFileMse();
    if (saved !== null) values.push(saved);
    const log = elements.logScale.checked;
    let low;
    let high;
    let ticks;
    if (log) {
      low = 10 ** Math.floor(Math.log10(Math.max(1e-7, Math.min(...values))));
      high = 10 ** Math.ceil(Math.log10(Math.max(...values)));
      if (high <= low) high = low * 10;
      ticks = [];
      for (let tick = low; tick <= high * 1.0001; tick *= 10) ticks.push(tick);
    } else {
      const step = niceStep(Math.max(...values, 1e-6), 4);
      low = 0;
      high = Math.ceil(Math.max(...values, 1e-6) / step) * step;
      ticks = [];
      for (let tick = 0; tick <= high + step / 2; tick += step) ticks.push(tick);
    }
    const total = totalEpochs();
    const x = (epoch) => plot.left + (epoch / total) * (plot.right - plot.left);
    const y = (value) => {
      const fraction = log
        ? (Math.log10(Math.max(value, low)) - Math.log10(low)) / (Math.log10(high) - Math.log10(low))
        : (value - low) / (high - low);
      return plot.bottom - fraction * (plot.bottom - plot.top);
    };
    return { width, height, plot, ticks, total, x, y, saved };
  }

  function renderLegend(saved) {
    const items = activeSeries().map((series) => {
      const item = document.createElement("li");
      const key = document.createElement("span");
      key.className = "curve-key";
      key.style.background = series.color;
      item.append(key, document.createTextNode(series.name));
      return item;
    });
    if (saved !== null) {
      const item = document.createElement("li");
      const key = document.createElement("span");
      key.className = "curve-key is-marker";
      item.append(key, document.createTextNode(`Saved file (${precisionName()})`));
      items.push(item);
    }
    elements.curveLegend.replaceChildren(...items);
  }

  function renderCurve() {
    if (!curve.points.length) return;
    const geometry = curveGeometry();
    const { width, height, plot, ticks, total, x, y, saved } = geometry;
    const svg = elements.curve;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();

    for (const tick of ticks) {
      svgElement("line", { class: "grid", x1: plot.left, x2: plot.right, y1: y(tick), y2: y(tick) }, svg);
      svgElement("text", { class: "tick", x: plot.left - 6, y: y(tick) + 3, "text-anchor": "end" }, svg)
        .textContent = formatMse(tick);
    }
    const xStep = niceStep(total, 4);
    for (let epoch = 0; epoch <= total; epoch += xStep) {
      svgElement("text", {
        class: "tick",
        x: x(epoch),
        y: plot.bottom + 15,
        "text-anchor": epoch === 0 ? "start" : epoch + xStep > total ? "end" : "middle",
      }, svg).textContent = format.format(epoch);
    }

    const labels = [];
    for (const series of activeSeries()) {
      const path = curve.points
        .map((point, index) => `${index ? "L" : "M"}${x(point.epoch).toFixed(1)},${y(point[series.key]).toFixed(1)}`)
        .join("");
      svgElement("path", { class: "series", d: path, stroke: series.color }, svg);
      const last = curve.points.at(-1);
      svgElement("circle", {
        cx: x(last.epoch), cy: y(last[series.key]), r: 4,
        fill: series.color, stroke: "var(--paper)", "stroke-width": 2,
      }, svg);
      /* With two series the end labels name them, so identity is not color alone. */
      const name = activeSeries().length > 1 ? `${series.short} ` : "";
      labels.push({ x: x(last.epoch), y: y(last[series.key]), text: name + formatMse(last[series.key]) });
    }
    if (saved !== null) {
      svgElement("circle", {
        cx: x(total), cy: y(saved), r: 5,
        fill: "var(--paper)", stroke: "var(--ink)", "stroke-width": 2,
      }, svg);
      /* At 64 bits the file equals the trained network: one label is enough. */
      if (Math.abs(saved - curve.points.at(-1).all) > curve.points.at(-1).all * 0.01) {
        labels.push({ x: x(total), y: y(saved), text: `saved ${formatMse(saved)}` });
      }
    }
    /* Keep end labels 12px apart; a moved label gets a leader line. */
    labels.sort((left, right) => left.y - right.y);
    let previous = -Infinity;
    for (const label of labels) {
      label.labelY = Math.max(label.y, previous + 12);
      previous = label.labelY;
    }
    /* Labels pushed below the plot move back up as a block. */
    let next = plot.bottom + 4;
    for (const label of [...labels].reverse()) {
      label.labelY = Math.min(label.labelY, next);
      next = label.labelY - 12;
    }
    for (const label of labels) {
      if (Math.abs(label.labelY - label.y) > 1) {
        svgElement("line", {
          class: "crosshair", x1: label.x + 5, y1: label.y, x2: label.x + 9, y2: label.labelY - 3,
        }, svg);
      }
      svgElement("text", { class: "end-label", x: label.x + 10, y: label.labelY + 1 }, svg)
        .textContent = label.text;
    }

    renderLegend(saved);
    renderCurveFocus(geometry);
    const first = curve.points[0];
    const last = curve.points.at(-1);
    elements.curveSummary.textContent =
      `Mean squared error over all pixels: ${formatMse(first.all)} at epoch 0, ` +
      `${formatMse(last.all)} at epoch ${format.format(last.epoch)}` +
      (saved !== null ? `; ${formatMse(saved)} from the saved file.` : ".");
  }

  /* Crosshair and tooltip for the point nearest the pointer or the keyboard. */
  function renderCurveFocus(geometry = curveGeometry()) {
    const tooltip = elements.curveTooltip;
    if (curve.focus < 0 || curve.focus >= curve.points.length) {
      tooltip.hidden = true;
      return;
    }
    const point = curve.points[curve.focus];
    const { plot, x } = geometry;
    const left = x(point.epoch);
    svgElement("line", { class: "crosshair", x1: left, x2: left, y1: plot.top, y2: plot.bottom }, elements.curve);
    const rows = [document.createElement("div")];
    const title = document.createElement("span");
    title.textContent = `Epoch ${format.format(point.epoch)}`;
    rows[0].append(title);
    for (const series of activeSeries()) {
      const row = document.createElement("div");
      const key = document.createElement("span");
      key.className = "curve-key";
      key.style.background = series.color;
      const value = document.createElement("strong");
      value.textContent = formatMse(point[series.key]);
      const name = document.createElement("span");
      name.textContent = series.name;
      row.append(key, value, name);
      rows.push(row);
    }
    tooltip.replaceChildren(...rows);
    tooltip.hidden = false;
    const flip = left + 12 + tooltip.offsetWidth > elements.curve.clientWidth;
    tooltip.style.left = `${flip ? left - 12 - tooltip.offsetWidth : left + 12}px`;
  }

  function focusCurveAt(index) {
    curve.focus = Math.max(0, Math.min(curve.points.length - 1, index));
    renderCurve();
  }

  function curvePointer(event) {
    const rect = elements.curve.getBoundingClientRect();
    const { x } = curveGeometry();
    const pointerX = event.clientX - rect.left;
    let best = 0;
    for (let index = 1; index < curve.points.length; index += 1) {
      if (Math.abs(x(curve.points[index].epoch) - pointerX) < Math.abs(x(curve.points[best].epoch) - pointerX)) {
        best = index;
      }
    }
    focusCurveAt(best);
  }

  function curveKey(event) {
    const stride = Math.max(1, Math.round(curve.points.length / 40));
    const moves = {
      ArrowLeft: curve.focus - stride,
      ArrowRight: curve.focus + stride,
      Home: 0,
      End: curve.points.length - 1,
    };
    if (event.key in moves) {
      event.preventDefault();
      focusCurveAt(curve.focus < 0 ? curve.points.length - 1 : moves[event.key]);
    } else if (event.key === "Escape") {
      curve.focus = -1;
      renderCurve();
    }
  }

  function setRunning(value) {
    running = value;
    for (const control of [
      ...knobs,
      elements.size,
      elements.precision,
      elements.imageFile,
      ...elements.presets,
    ]) {
      control.disabled = value;
    }
    elements.train.disabled = value;
    elements.shapeButton.disabled = value;
    elements.skip.disabled = !value;
    elements.train.textContent = wasm._inr_web_epoch() > 0 && !value ? "Compress again" : "Compress image";
  }

  /* Smaller steps early, while the picture changes fastest. */
  function animationStep(epoch, total) {
    const scale = total / 3000;
    if (epoch < CHECKPOINTS[total][1]) return Math.max(1, Math.round(2 * scale));
    if (epoch < CHECKPOINTS[total][2]) return Math.max(1, Math.round(10 * scale));
    return Math.max(1, Math.round(25 * scale));
  }

  function train() {
    startModel();
    finishNow = false;
    setRunning(true);
    setStatus("Training: each epoch visits every training pixel once in random order.");
    const total = totalEpochs();
    const checkpoints = CHECKPOINTS[total];
    const started = performance.now();
    let secondsPerEpoch = 0;
    const frame = () => {
      let epoch = wasm._inr_web_epoch();
      const budget = finishNow ? SKIP_BUDGET_MS : FRAME_BUDGET_MS;
      const frameStart = performance.now();
      do {
        const next = checkpoints.find((checkpoint) => checkpoint > epoch);
        const affordable =
          secondsPerEpoch > 0 ? Math.max(1, Math.floor(budget / 1000 / secondsPerEpoch)) : 1;
        const wanted = finishNow ? affordable : Math.min(affordable, animationStep(epoch, total));
        const count = Math.min(wanted, next - epoch);
        const stepStart = performance.now();
        const reached = wasm._inr_web_train(count);
        if (reached < 0) {
          setRunning(false);
          setStatus("Training stopped: the network produced a non-finite value.");
          return;
        }
        secondsPerEpoch = (performance.now() - stepStart) / 1000 / Math.max(1, reached - epoch);
        epoch = reached;
        recordCurve();
        if (checkpoints.includes(epoch)) recordCheckpoint();
      } while (finishNow && epoch < total && performance.now() - frameStart < budget);
      paintOutput();
      showMetrics();
      renderCurve();
      if (epoch < total) {
        const remaining = secondsPerEpoch * (total - epoch);
        if (finishNow && remaining > 3) {
          elements.epochLabel.textContent += ` · ~${Math.ceil(remaining)} s left`;
        }
        requestAnimationFrame(frame);
        return;
      }
      trainingSeconds = (performance.now() - started) / 1000;
      writeFile();
      setRunning(false);
      announceDone();
    };
    requestAnimationFrame(frame);
  }

  function announceDone() {
    const heldOut = elements.missing.checked
      ? ` The ${format.format(pixels - wasm._inr_web_training_samples())} unseen pixels have MSE ${wasm._inr_web_mse(STORED, 1).toFixed(5)}.`
      : "";
    const trainedMse = wasm._inr_web_mse(LIVE, 0);
    const fileMse = wasm._inr_web_mse(STORED, 0);
    const rounding =
      roundingHurt(trainedMse, fileMse)
        ? ` Rounding to ${precisionName()} raised the error from ${trainedMse.toFixed(5)} to ${fileMse.toFixed(5)}; try more bits.`
        : "";
    setStatus(
      `Done in ${trainingSeconds.toFixed(1)} s. ${format.format(pixels)} pixels from ${format.format(wasm._inr_web_parameters())} parameters stored as ${precisionName()}.${rounding}${heldOut}`,
    );
  }

  function probe(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));
    const column = Math.min(side - 1, Math.floor(x * side));
    const row = Math.min(side - 1, Math.floor(y * side));
    const index = row * side + column;
    const keyX = column / (side - 1);
    const keyY = row / (side - 1);
    const heldOutNote = wasm._inr_web_is_held_out(index) ? " · never trained on" : "";
    const saved = wasm._inr_web_has_file()
      ? ` · saved file ${wasm._inr_web_pixel(STORED, index).toFixed(3)}`
      : "";
    elements.probe.textContent =
      `predict(${keyX.toFixed(3)}, ${keyY.toFixed(3)}): original ${wasm._inr_web_target(index).toFixed(3)}` +
      ` · trained ${wasm._inr_web_pixel(LIVE, index).toFixed(3)}${saved}${heldOutNote}`;
  }

  function download() {
    if (!modelBytes) return;
    const name =
      `${customName ? "image" : shapeName}-${side}px-${elements.frequencies.value}f-` +
      `${elements.hidden1.value}x${elements.hidden2.value}-${bits()}bit` +
      `${elements.missing.checked ? "-missing" : ""}.model`;
    const url = URL.createObjectURL(new Blob([modelBytes], { type: "application/octet-stream" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: name });
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* Decode through an <img>, which handles every format the browser can
   * show (including SVG and photo orientation), then scale the whole picture
   * to fit the grid on black. Shrinking at most by half per step averages
   * neighbouring pixels instead of skipping them. */
  async function imageBrightness(blob, gridSide) {
    const url = URL.createObjectURL(blob);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const width = image.naturalWidth || 512;
      const height = image.naturalHeight || 512;
      let size = Math.max(gridSide, Math.min(1024, Math.max(width, height)));
      const scale = size / Math.max(width, height);
      let canvas = blackCanvas(size);
      canvas
        .getContext("2d")
        .drawImage(
          image,
          (size - width * scale) / 2,
          (size - height * scale) / 2,
          width * scale,
          height * scale,
        );
      while (size > gridSide) {
        size = Math.max(gridSide, Math.ceil(size / 2));
        const next = blackCanvas(size);
        next.getContext("2d").drawImage(canvas, 0, 0, size, size);
        canvas = next;
      }
      const { data } = canvas.getContext("2d").getImageData(0, 0, gridSide, gridSide);
      return Array.from({ length: gridSide * gridSide }, (_, index) => {
        const [red, green, blue] = data.subarray(index * 4, index * 4 + 3);
        return (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255;
      });
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function blackCanvas(size) {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.fillStyle = "#000";
    context.fillRect(0, 0, size, size);
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    return canvas;
  }

  /* Built-in pictures in a 100×100 box on black. The heart comes from the C
   * code, the same one the terminal demo trains. The others are deliberately
   * busier: fine detail, many edges and several gray levels. They are drawn
   * here and scaled like an uploaded image. */
  const around = (count, draw) =>
    Array.from({ length: count }, (_, index) => draw((index * 360) / count, index)).join("");
  const polar = (radius, turn) =>
    `${(50 + radius * Math.cos(turn)).toFixed(1)},${(50 + radius * Math.sin(turn)).toFixed(1)}`;

  const SHAPES = {
    heart: null,
    spiral: `<polyline fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" points="${Array.from(
      { length: 241 },
      (_, step) => polar(3 + (step / 240) * 43, (step / 240) * 6.5 * Math.PI),
    ).join(" ")}"/>`,
    gear:
      around(9, (angle) =>
        `<rect x="44" y="3" width="12" height="18" fill="#ddd" transform="rotate(${angle} 50 50)"/>`) +
      '<circle cx="50" cy="50" r="35" fill="#ddd"/><circle cx="50" cy="50" r="23" fill="#000"/>' +
      around(3, (angle) =>
        `<rect x="46" y="26" width="8" height="24" fill="#888" transform="rotate(${angle} 50 50)"/>`) +
      '<circle cx="50" cy="50" r="10" fill="#fff"/><circle cx="50" cy="50" r="4" fill="#000"/>',
    flower:
      '<rect x="46" y="55" width="8" height="45" fill="#666"/>' +
      '<ellipse cx="30" cy="84" rx="18" ry="7" fill="#999" transform="rotate(30 30 84)"/>' +
      '<ellipse cx="70" cy="80" rx="18" ry="7" fill="#999" transform="rotate(-30 70 80)"/>' +
      around(8, (angle, petal) =>
        `<ellipse cx="50" cy="19" rx="8" ry="17" fill="${petal % 2 ? "#aaa" : "#fff"}" transform="rotate(${angle} 50 40)"/>`) +
      '<circle cx="50" cy="40" r="13" fill="#444"/><circle cx="50" cy="40" r="6" fill="#ccc"/>',
    landscape:
      '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0" stop-color="#222"/><stop offset="1" stop-color="#999"/></linearGradient></defs>' +
      '<rect width="100" height="66" fill="url(#sky)"/>' +
      '<circle cx="76" cy="20" r="11" fill="#fff"/>' +
      '<polygon points="0,66 30,20 60,66" fill="#555"/><polygon points="30,20 20,36 27,33 32,39 41,37" fill="#eee"/>' +
      '<polygon points="34,66 68,34 100,66" fill="#333"/><polygon points="68,34 58,44 66,42 71,47 79,45" fill="#ddd"/>' +
      '<rect y="66" width="100" height="34" fill="#444"/>' +
      '<path d="M58 72H94M66 82H86M71 92H81M6 78H38M20 90H52" stroke="#ccc" stroke-width="4"/>',
    sailboat:
      '<rect width="100" height="68" fill="#555"/><circle cx="18" cy="20" r="11" fill="#eee"/>' +
      '<rect x="49" y="8" width="4" height="62" fill="#ccc"/>' +
      '<polygon points="46,12 46,62 14,62" fill="#fff"/><polygon points="57,20 57,62 86,62" fill="#bbb"/>' +
      '<polygon points="10,68 92,68 76,82 26,82" fill="#111"/>' +
      '<path d="M0 88Q8 80 17 88T34 88T51 88T68 88T85 88T102 88M0 97Q8 91 17 97T34 97T51 97T68 97T85 97T102 97" fill="none" stroke="#ddd" stroke-width="4"/>',
    cat:
      '<polygon points="12,8 44,28 14,52" fill="#aaa"/><polygon points="88,8 56,28 86,52" fill="#aaa"/>' +
      '<polygon points="18,18 33,29 19,40" fill="#444"/><polygon points="82,18 67,29 81,40" fill="#444"/>' +
      '<ellipse cx="50" cy="59" rx="38" ry="34" fill="#aaa"/>' +
      '<ellipse cx="34" cy="50" rx="10" ry="8" fill="#fff"/><ellipse cx="66" cy="50" rx="10" ry="8" fill="#fff"/>' +
      '<ellipse cx="34" cy="50" rx="3" ry="8" fill="#000"/><ellipse cx="66" cy="50" rx="3" ry="8" fill="#000"/>' +
      '<polygon points="43,63 57,63 50,71" fill="#222"/>' +
      '<path d="M50 71Q45 82 36 76M50 71Q55 82 64 76" fill="none" stroke="#222" stroke-width="3.5"/>' +
      '<path d="M30 68L3 62M30 74L5 82M70 68L97 62M70 74L95 82" stroke="#fff" stroke-width="3"/>',
    snowflake:
      around(6, (angle) =>
        `<path d="M50 50V5M50 34L37 23M50 34L63 23M50 19L42 11M50 19L58 11" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" transform="rotate(${angle} 50 50)"/>`) +
      '<circle cx="50" cy="50" r="9" fill="#999"/>',
    butterfly: [1, -1].map((mirror) =>
      `<g transform="translate(50 0) scale(${mirror} 1)">` +
      '<path d="M3 45C10 8 46 2 47 22C48 44 30 52 3 50Z" fill="#ddd"/>' +
      '<path d="M3 52C34 50 46 66 36 82C26 98 8 82 3 60Z" fill="#999"/>' +
      '<circle cx="31" cy="25" r="9" fill="#333"/><circle cx="31" cy="25" r="4" fill="#fff"/>' +
      '<circle cx="24" cy="70" r="7" fill="#222"/>' +
      '<path d="M2 28Q8 12 18 6" fill="none" stroke="#fff" stroke-width="3"/></g>').join("") +
      '<ellipse cx="50" cy="52" rx="5" ry="30" fill="#777"/><circle cx="50" cy="24" r="6" fill="#777"/>',
    sunburst:
      around(12, (_, ray) =>
        `<polygon points="50,50 ${polar(75, (ray * Math.PI) / 6)} ${polar(75, ((ray + 0.5) * Math.PI) / 6)}" fill="#ccc"/>`) +
      '<circle cx="50" cy="50" r="23" fill="#000"/><circle cx="50" cy="50" r="17" fill="#fff"/>' +
      '<circle cx="50" cy="50" r="9" fill="#555"/>',
  };

  /* Any shape but the one showing, so every click changes the picture. */
  function useRandomShape() {
    if (running) return;
    const choices = Object.keys(SHAPES).filter((name) => customName || name !== shapeName);
    const name = choices[Math.floor(Math.random() * choices.length)];
    if (SHAPES[name] === null) {
      useHeart();
      return;
    }
    const svg =
      '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 100 100">' +
      `<rect width="100" height="100" fill="#000"/>${SHAPES[name]}</svg>`;
    useImage(new Blob([svg], { type: "image/svg+xml" }), name, true);
  }

  async function useImage(blob, name, isShape = false) {
    if (!blob) return;
    if (running) {
      setStatus("Wait for training to finish, then add the image again.");
      return;
    }
    if (blob.type && !blob.type.startsWith("image/")) {
      setStatus(`${name} is not an image.`);
      return;
    }
    let brightness;
    try {
      brightness = await imageBrightness(blob, Number(elements.size.value));
    } catch (error) {
      console.error(error);
      setStatus(`This browser could not read ${name}. Try a PNG, JPEG, WebP, GIF or SVG.`);
      return;
    }
    if (running) return;
    brightness.forEach((value, index) => wasm._inr_web_set_custom_pixel(index, value));
    wasm._inr_web_use_custom_image(1);
    customName = isShape ? null : name;
    shapeName = isShape ? name : null;
    customBlob = blob;
    elements.imageName.textContent = isShape ? `Built-in ${name}` : name;
    elements.imageFile.value = "";
    startModel();
    setRunning(false);
    setStatus(
      isShape
        ? `Drew a ${name}. Compress the image to train.`
        : `Loaded ${name}, scaled to ${side}×${side} grayscale. Compress the image to train.`,
    );
  }

  /* Ctrl+V / Cmd+V anywhere on the page. Copying an image in a browser or an
   * image editor puts the picture itself on the clipboard. */
  function pastedImage(event) {
    const items = Array.from(event.clipboardData?.items ?? []);
    const item = items.find((entry) => entry.kind === "file" && entry.type.startsWith("image/"));
    if (item) {
      event.preventDefault();
      const file = item.getAsFile();
      useImage(file, file?.name && file.name !== "image.png" ? file.name : "Pasted image");
    } else if (items.some((entry) => entry.type === "text/plain")) {
      setStatus("The clipboard holds text, not a picture. Use Copy image on the picture, then paste.");
    }
  }

  function useHeart() {
    if (running) return;
    wasm._inr_web_use_custom_image(0);
    customName = null;
    customBlob = null;
    shapeName = "heart";
    elements.imageName.textContent = "Built-in heart";
    elements.imageFile.value = "";
    startModel();
    setRunning(false);
    setStatus("Drew the heart. Compress the image to train.");
  }

  /* A new size rescales your picture and starts from that size's first preset. */
  async function sizeChanged() {
    if (running) return;
    if (customBlob) {
      const brightness = await imageBrightness(customBlob, Number(elements.size.value));
      brightness.forEach((value, index) => wasm._inr_web_set_custom_pixel(index, value));
    }
    const group = elements.presetGroups.find((entry) => entry.dataset.side === elements.size.value);
    applyPreset(group.querySelector("[data-preset]"));
  }

  function knobsChanged() {
    if (running) return;
    startModel();
    setRunning(false);
    setStatus("Settings changed. Compress the image to train this network.");
  }

  /* Precision only affects the file, so a trained network is simply re-saved. */
  function precisionChanged() {
    if (running) return;
    readKnobs();
    if (trained()) {
      writeFile();
      announceDone();
    } else {
      showBudget();
    }
  }

  function applyPreset(button) {
    const [frequencies, hidden1, hidden2, precision, epochs] = button.dataset.preset.split(",");
    elements.frequencies.value = frequencies;
    elements.hidden1.value = hidden1;
    elements.hidden2.value = hidden2;
    elements.precision.value = precision;
    elements.epochs.value = epochs;
    knobsChanged();
  }

  function fail(error) {
    console.error(error);
    elements.runtime.textContent = "Load failed";
    elements.runtime.className = "is-error";
    elements.startupError.hidden = false;
    elements.startupError.textContent = `The C / WebAssembly runtime did not start: ${error.message ?? error}`;
    setStatus("Unavailable");
  }

  async function main() {
    if (typeof createInrModule !== "function") throw new Error("inr.js did not load");
    wasm = await createInrModule({
      locateFile: (path, prefix) => `${prefix}${path}?v=20261222.4`,
      printErr: (message) => console.error(`[C/Wasm] ${message}`),
    });
    side = wasm._inr_web_side();
    pixels = side * side;
    elements.frequencies.max = wasm._inr_web_max_frequencies();
    elements.hidden1.max = wasm._inr_web_max_hidden();
    elements.hidden2.max = wasm._inr_web_max_hidden();
    elements.runtime.textContent = "C / Wasm ready";
    elements.runtime.className = "is-ready";

    startModel();
    setRunning(false);
    setStatus("Random weights decode to noise. Compress the image to train.");

    elements.form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (!running) train();
    });
    for (const knob of knobs) {
      knob.addEventListener("change", knobsChanged);
    }
    /* Sliders update the shape and byte budget while they move. */
    for (const slider of [elements.frequencies, elements.hidden1, elements.hidden2]) {
      slider.addEventListener("input", () => {
        if (!running) startModel();
      });
    }
    elements.precision.addEventListener("change", precisionChanged);
    elements.size.addEventListener("change", sizeChanged);
    elements.logScale.addEventListener("change", renderCurve);
    elements.curve.addEventListener("pointermove", curvePointer);
    elements.curve.addEventListener("pointerleave", () => {
      curve.focus = -1;
      renderCurve();
    });
    elements.curve.addEventListener("keydown", curveKey);
    elements.curve.addEventListener("focus", () => focusCurveAt(curve.points.length - 1));
    elements.curve.addEventListener("blur", () => {
      curve.focus = -1;
      renderCurve();
    });
    new ResizeObserver(() => renderCurve()).observe(elements.curve);
    for (const button of elements.presets) {
      button.addEventListener("click", () => applyPreset(button));
    }
    elements.skip.addEventListener("click", () => {
      finishNow = true;
    });
    elements.download.addEventListener("click", download);
    for (const canvas of [elements.target, elements.output, elements.fileCanvas]) {
      canvas.addEventListener("pointermove", probe);
    }
    elements.imageFile.addEventListener("change", () => {
      const [file] = elements.imageFile.files;
      useImage(file, file?.name);
    });
    elements.shapeButton.addEventListener("click", useRandomShape);
    document.addEventListener("paste", pastedImage);
    document.addEventListener("dragover", (event) => {
      if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
    });
    document.addEventListener("drop", (event) => {
      if (!event.dataTransfer?.files.length) return;
      event.preventDefault();
      const [file] = event.dataTransfer.files;
      useImage(file, file.name);
    });
    window.__inrAppReady = true;
  }

  main().catch(fail);
})();
