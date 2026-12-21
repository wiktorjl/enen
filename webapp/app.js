"use strict";

const TRAIN_DATA_URL = "assets/optdigits.tra";
const TEST_DATA_URL = "assets/optdigits.tes";
const WASM_URL = "enen.wasm?v=20261221";
const SOURCE_URL = "assets/nn.c";
const TRAIN_DATA_PATH = "/optdigits.tra";
const TEST_DATA_PATH = "/optdigits.tes";
const MODEL_PATH = "/last-validated.model";
const STARTUP_TIMEOUT_MS = 15000;
const DRAWING_MEMORY_PADDING = 24;
const DRAW_STROKE_WIDTH = 22;
const ERASER_STROKE_WIDTH = 34;
const TRAINING_SEED = 5;
const TRAINING_BATCH_SIZE = 128;
const FAST_TRAINING_BATCH_SIZE = 100000;
const VISUALIZATION_INTERVAL_MS = 500;
const RECOGNITION_VISUALIZATION_INTERVAL_MS = 150;
const RECOGNITION_TRANSITION_MS = 110;
const SYNTHETIC_TRAINING_PER_DIGIT = 80;
const DRAWING_CHECK_PER_DIGIT = 16;
const MINIMUM_TEST_ACCURACY = 0.94;
const MINIMUM_DRAWING_ACCURACY = 0.8;
const MINIMUM_DRAWING_CLASS_ACCURACY = 0.65;

const ui = {
  brand: document.querySelector(".brand"),
  trainTab: document.querySelector("#train-tab"),
  recognizeTab: document.querySelector("#recognize-tab"),
  trainPanel: document.querySelector("#train-panel"),
  recognitionPanel: document.querySelector("#recognition-panel"),
  sourceButton: document.querySelector("#source-button"),
  sourceDialog: document.querySelector("#source-dialog"),
  sourceCloseButton: document.querySelector("#source-close-button"),
  runtimeStatus: document.querySelector("#runtime-status"),
  setupView: document.querySelector("#setup-view"),
  modelOptions: document.querySelector("#model-options"),
  architecture: document.querySelector("#architecture"),
  architectureNote: document.querySelector("#architecture-note"),
  epochs: document.querySelector("#epochs"),
  epochsValue: document.querySelector("#epochs-value"),
  learningRate: document.querySelector("#learning-rate"),
  newModelButton: document.querySelector("#new-model-button"),
  trainingStatus: document.querySelector("#training-status"),
  trainButton: document.querySelector("#train-button"),
  trainingStage: document.querySelector("#training-stage"),
  trainingStageTitle: document.querySelector("#training-stage-title"),
  networkCanvas: document.querySelector("#network-canvas"),
  networkStatus: document.querySelector("#network-status"),
  networkShape: document.querySelector("#network-shape"),
  networkSampleCanvas: document.querySelector("#network-sample-canvas"),
  networkSampleLabel: document.querySelector("#network-sample-label"),
  networkSampleCaption: document.querySelector("#network-sample-caption"),
  storageStatus: document.querySelector("#storage-status"),
  visualizationStatus: document.querySelector("#visualization-status"),
  layerSummary: document.querySelector("#layer-summary"),
  trainingProgress: document.querySelector("#training-progress"),
  epochLabel: document.querySelector("#epoch-label"),
  testAccuracy: document.querySelector("#test-accuracy"),
  testLoss: document.querySelector("#test-loss"),
  drawingAccuracy: document.querySelector("#drawing-accuracy"),
  modelStatus: document.querySelector("#model-status"),
  recognitionModelStatus: document.querySelector("#recognition-model-status"),
  recognitionDescription: document.querySelector("#recognition-description"),
  pauseAnimationButton: document.querySelector("#pause-animation-button"),
  skipAnimationButton: document.querySelector("#skip-animation-button"),
  completionActions: document.querySelector("#completion-actions"),
  configureAgainButton: document.querySelector("#configure-again-button"),
  goRecognizeButton: document.querySelector("#go-recognize-button"),
  trainingAnnouncement: document.querySelector("#training-announcement"),
  drawingCanvas: document.querySelector("#drawing-canvas"),
  canvasMessage: document.querySelector("#canvas-message"),
  drawToolButton: document.querySelector("#draw-tool-button"),
  eraserToolButton: document.querySelector("#eraser-tool-button"),
  clearButton: document.querySelector("#clear-button"),
  exampleButton: document.querySelector("#example-button"),
  predictionDigit: document.querySelector("#prediction-digit"),
  predictionConfidence: document.querySelector("#prediction-confidence"),
  predictionAnnouncement: document.querySelector("#prediction-announcement"),
  probabilities: document.querySelector("#probabilities"),
  sourceCode: document.querySelector("#source-code"),
  sourceStatus: document.querySelector("#source-status"),
  startupFallback: document.querySelector("#startup-fallback"),
};

const state = {
  wasm: null,
  drawingChecks: [],
  readyForTraining: false,
  training: false,
  modelReady: false,
  configured: false,
  animationPaused: false,
  skipAnimation: false,
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  sourceLoaded: false,
  sourceLoading: false,
  storageAvailable: true,
  storedModelLoaded: false,
  activeTab: "train",
  currentConfig: null,
  nextSeed: TRAINING_SEED,
  modelTrained: false,
  drawing: false,
  drawingTool: "draw",
  strokeTool: "draw",
  activePointerId: null,
  lastDrawingPoint: null,
  hasInk: false,
  recognitionFrame: 0,
  networkVisualizationAt: 0,
  networkVisualizationVersion: 0,
  announcePrediction: false,
  exampleIndex: 0,
};

let networkRenderer = null;

const drawingMemoryCanvas = document.createElement("canvas");
let drawingContext = null;
let drawingMemoryContext = null;

function setBadge(element, text, mode = "neutral") {
  element.textContent = text;
  element.classList.toggle("is-ready", mode === "ready");
  element.classList.toggle("is-error", mode === "error");
}

function selectedConfiguration() {
  const [firstHidden, secondHidden] = ui.architecture.value
    .split(",")
    .map(Number);
  return {
    firstHidden,
    secondHidden,
    epochs: Number(ui.epochs.value),
    learningRate: Number(ui.learningRate.value),
  };
}

function parameterCount({ firstHidden, secondHidden }) {
  return (64 + 1) * firstHidden +
    (firstHidden + 1) * secondHidden +
    (secondHidden + 1) * 10;
}

function updateConfigurationCopy() {
  const config = selectedConfiguration();
  ui.epochsValue.value = String(config.epochs);
  ui.epochsValue.textContent = String(config.epochs);
  ui.architectureNote.textContent =
    `${parameterCount(config).toLocaleString()} trainable parameters`;
}

function setSetupControlsDisabled(disabled) {
  ui.architecture.disabled = disabled;
  ui.epochs.disabled = disabled;
  ui.learningRate.disabled = disabled;
  ui.newModelButton.disabled = disabled || !state.readyForTraining;
  ui.trainButton.disabled = disabled || !state.readyForTraining;
}

function switchTab(name, moveFocus = false) {
  const entries = [
    { name: "train", tab: ui.trainTab, panel: ui.trainPanel },
    { name: "recognize", tab: ui.recognizeTab, panel: ui.recognitionPanel },
  ];
  const selected = entries.find((entry) => entry.name === name);
  if (!selected) return;

  for (const entry of entries) {
    const active = entry === selected;
    entry.tab.classList.toggle("is-active", active);
    entry.tab.setAttribute("aria-selected", String(active));
    entry.tab.tabIndex = active ? 0 : -1;
    entry.panel.hidden = !active;
  }
  state.activeTab = name;
  if (moveFocus) selected.tab.focus();
  networkRenderer?.redraw();
}

function handleTabKeydown(event) {
  const tabs = [ui.trainTab, ui.recognizeTab];
  const current = tabs.indexOf(event.currentTarget);
  let next = current;
  if (event.key === "ArrowRight") next = (current + 1) % tabs.length;
  else if (event.key === "ArrowLeft") next = (current - 1 + tabs.length) % tabs.length;
  else if (event.key === "Home") next = 0;
  else if (event.key === "End") next = tabs.length - 1;
  else return;
  event.preventDefault();
  switchTab(tabs[next].dataset.tab, true);
}

function showTrainingStage(show) {
  ui.setupView.hidden = show;
  ui.trainingStage.hidden = !show;
  if (show) {
    void nextPaint().then(() => networkRenderer?.redraw());
  }
}

function resetMetrics() {
  ui.testAccuracy.textContent = "—";
  ui.testLoss.textContent = "—";
  ui.drawingAccuracy.textContent = "—";
}

function setRecognitionEnabled(enabled, savingWarning = "") {
  state.modelReady = enabled;
  ui.recognitionPanel.classList.toggle("is-disabled", !enabled);
  ui.recognitionPanel.setAttribute("aria-disabled", String(!enabled));
  ui.drawingCanvas.setAttribute("aria-disabled", String(!enabled));
  ui.drawToolButton.disabled = !enabled;
  ui.eraserToolButton.disabled = !enabled;
  ui.clearButton.disabled = !enabled;
  ui.exampleButton.disabled = !enabled;
  updateCanvasToolCopy();
  ui.recognitionDescription.textContent = savingWarning ||
    "The centered drawing is evaluated by the trained C model.";
  let text = state.training ? "Training" : "Train first";
  if (enabled) text = savingWarning ? "This tab only" : "Model ready";
  const mode = enabled ? "ready" : "neutral";
  setBadge(ui.modelStatus, text, mode);
  setBadge(ui.recognitionModelStatus, text, mode);
  state.networkVisualizationAt = 0;
  resetPrediction();
}

function updateCanvasToolCopy() {
  if (!state.modelReady) {
    ui.canvasMessage.textContent = state.training
      ? "You can draw when training finishes."
      : "Train a model to start drawing.";
  } else if (state.drawingTool === "erase") {
    ui.canvasMessage.textContent = state.hasInk
      ? "Drag over the digit to erase ink"
      : "Nothing to erase — select Draw to add ink";
  } else {
    ui.canvasMessage.textContent = "Draw anywhere — centering is automatic";
  }
  ui.drawingCanvas.setAttribute(
    "aria-label",
    state.drawingTool === "erase"
      ? "Erase parts of the handwritten digit"
      : "Draw one digit from zero through nine",
  );
}

function applyDrawingTool(tool = state.drawingTool) {
  const erasing = tool === "erase";
  for (const context of [drawingContext, drawingMemoryContext]) {
    if (!context) continue;
    context.globalCompositeOperation = erasing
      ? "destination-out"
      : "source-over";
    context.lineWidth = erasing ? ERASER_STROKE_WIDTH : DRAW_STROKE_WIDTH;
    context.strokeStyle = "#ffffff";
  }
}

function setDrawingTool(tool) {
  if (tool !== "draw" && tool !== "erase") return;
  state.drawingTool = tool;
  const erasing = tool === "erase";
  ui.drawToolButton.setAttribute("aria-pressed", String(!erasing));
  ui.eraserToolButton.setAttribute("aria-pressed", String(erasing));
  ui.drawingCanvas.classList.toggle("is-erasing", erasing);
  ui.drawingCanvas.dataset.tool = tool;
  applyDrawingTool();
  updateCanvasToolCopy();
}

function setCanvasInkState(hasInk) {
  state.hasInk = hasInk;
  ui.recognitionPanel.classList.toggle("has-ink", hasInk);
  updateCanvasToolCopy();
}

function initializeProbabilityRows() {
  ui.probabilities.innerHTML = Array.from({ length: 10 }, (_, digit) => `
    <div class="probability-row" data-digit="${digit}">
      <span>${digit}</span>
      <span class="probability-track"><span></span></span>
      <span class="probability-value">0%</span>
    </div>
  `).join("");
}

async function fetchBytes(url) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), STARTUP_TIMEOUT_MS);
  try {
    const response = await fetch(url, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`${url} returned ${response.status}`);
    }
    return new Uint8Array(await response.arrayBuffer());
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`${url} did not respond within 15 seconds`);
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function withTimeout(promise, message, milliseconds = STARTUP_TIMEOUT_MS) {
  let timeout;
  const deadline = new Promise((_, reject) => {
    timeout = setTimeout(
      () => reject(new Error(message)),
      milliseconds,
    );
  });
  return Promise.race([promise, deadline]).finally(() => clearTimeout(timeout));
}

function setupInterface() {
  const missing = Object.entries(ui)
    .filter(([name, element]) => name !== "startupFallback" && !element)
    .map(([name]) => name);
  if (missing.length > 0) {
    throw new Error(`The page markup is incomplete (${missing.join(", ")})`);
  }

  drawingContext = ui.drawingCanvas.getContext("2d", {
    willReadFrequently: true,
  });
  drawingMemoryCanvas.width = ui.drawingCanvas.width + DRAWING_MEMORY_PADDING * 2;
  drawingMemoryCanvas.height = ui.drawingCanvas.height + DRAWING_MEMORY_PADDING * 2;
  drawingMemoryContext = drawingMemoryCanvas.getContext("2d", {
    willReadFrequently: true,
  });
  if (!drawingContext || !drawingMemoryContext) {
    throw new Error("This browser could not create the drawing canvas");
  }

  for (const context of [drawingContext, drawingMemoryContext]) {
    context.lineCap = "round";
    context.lineJoin = "round";
    context.lineWidth = DRAW_STROKE_WIDTH;
    context.strokeStyle = "#ffffff";
  }
  setDrawingTool("draw");
}

function readNetworkSnapshot(initial = false) {
  const wasm = state.wasm;
  const layerCount = wasm._web_num_layers();
  const layerSizes = Array.from(
    { length: layerCount },
    (_, layer) => wasm._web_layer_size(layer),
  );
  if (layerCount !== 4 || layerSizes.some((size) => size <= 0)) {
    throw new Error("C runtime reported an invalid network architecture");
  }
  const activationCount = layerSizes.reduce((total, size) => total + size, 0);
  let activations;
  let label;
  if (initial) {
    label = wasm._web_copy_training_sample(0);
    if (label < 0 || wasm._web_inspect_input() < 0) {
      throw new Error("C runtime could not inspect the initial training example");
    }
    activations = new Float64Array(activationCount);
    let offset = 0;
    for (let layer = 0; layer < layerCount; layer += 1) {
      for (let node = 0; node < layerSizes[layer]; node += 1) {
        activations[offset++] = wasm._web_activation(layer, node);
      }
    }
  } else {
    const pointer = wasm._web_activation_snapshot();
    if (!pointer || wasm._web_activation_count() !== activationCount) {
      throw new Error("C runtime did not provide a complete activation snapshot");
    }
    const offset = pointer / Float64Array.BYTES_PER_ELEMENT;
    activations = Float64Array.from(
      wasm.HEAPF64.subarray(offset, offset + activationCount),
    );
    label = wasm._web_last_training_label();
  }

  const weights = [];
  for (let layer = 0; layer < layerCount - 1; layer += 1) {
    const pointer = wasm._web_layer_weights(layer);
    const count = layerSizes[layer] * layerSizes[layer + 1];
    if (!pointer) throw new Error("C runtime did not provide network weights");
    const offset = pointer / Float64Array.BYTES_PER_ELEMENT;
    weights.push(Float64Array.from(wasm.HEAPF64.subarray(offset, offset + count)));
  }
  if (label < 0 || label > 9 ||
      !activations.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) ||
      weights.some((matrix) => !matrix.every(Number.isFinite))) {
    throw new Error("C runtime produced a non-finite visualization state");
  }
  return {
    layerSizes,
    activations,
    weights,
    label,
    version: initial ? 0 : wasm._web_activation_version(),
  };
}

function renderTrainingSnapshot(initial = false, animate = true) {
  const snapshot = readNetworkSnapshot(initial);
  drawNetworkSample(ui.networkSampleCanvas, snapshot.activations.subarray(0, 64));
  ui.networkSampleLabel.textContent = String(snapshot.label);
  ui.networkSampleCaption.textContent = initial
    ? "Before the first weight update"
    : `Activation snapshot ${snapshot.version.toLocaleString()}`;
  ui.networkShape.textContent = snapshot.layerSizes.join(" → ");
  ui.networkStatus.textContent = initial
    ? "Training · initial weights"
    : `Training · sample ${snapshot.label}`;
  networkRenderer.transitionMs = ACTIVATION_TRANSITION_MS;
  networkRenderer.render(snapshot, animate && !state.reducedMotion);
  return snapshot;
}

function readLiveNetworkSnapshot() {
  const wasm = state.wasm;
  const layerCount = wasm._web_num_layers();
  const layerSizes = Array.from(
    { length: layerCount },
    (_, layer) => wasm._web_layer_size(layer),
  );
  if (layerCount !== 4 || layerSizes.some((size) => size <= 0)) {
    throw new Error("C runtime reported an invalid recognition architecture");
  }

  const activationCount = layerSizes.reduce((total, size) => total + size, 0);
  const activations = new Float64Array(activationCount);
  let activationOffset = 0;
  for (let layer = 0; layer < layerCount; layer += 1) {
    for (let node = 0; node < layerSizes[layer]; node += 1) {
      activations[activationOffset++] = wasm._web_activation(layer, node);
    }
  }

  const weights = [];
  for (let layer = 0; layer < layerCount - 1; layer += 1) {
    const pointer = wasm._web_layer_weights(layer);
    const count = layerSizes[layer] * layerSizes[layer + 1];
    if (!pointer) throw new Error("C runtime did not provide recognition weights");
    const offset = pointer / Float64Array.BYTES_PER_ELEMENT;
    weights.push(Float64Array.from(wasm.HEAPF64.subarray(offset, offset + count)));
  }

  if (!activations.every(
    (value) => Number.isFinite(value) && value >= 0 && value <= 1,
  ) || weights.some((matrix) => !matrix.every(Number.isFinite))) {
    throw new Error("C runtime produced an invalid recognition visualization");
  }
  state.networkVisualizationVersion += 1;
  return {
    layerSizes,
    activations,
    weights,
    label: null,
    version: state.networkVisualizationVersion,
  };
}

function renderRecognitionSnapshot(pixels) {
  // web_predict() averages several nearby variants for stability. For a
  // readable activation diagram, inspect the centered drawing itself once and
  // copy that one truthful C forward pass into the renderer.
  writeWasmInput(pixels);
  const directPrediction = state.wasm._web_inspect_input();
  if (directPrediction < 0) {
    throw new Error("C runtime could not inspect the centered drawing");
  }
  const snapshot = readLiveNetworkSnapshot();
  drawNetworkSample(ui.networkSampleCanvas, pixels);
  ui.networkSampleLabel.textContent = String(directPrediction);
  ui.networkSampleCaption.textContent = "Centered recognition input";
  ui.networkShape.textContent = snapshot.layerSizes.join(" → ");
  ui.networkStatus.textContent =
    `Recognizing · strongest direct output ${directPrediction}`;
  networkRenderer.transitionMs = RECOGNITION_TRANSITION_MS;
  networkRenderer.render(snapshot, !state.reducedMotion);
  state.networkVisualizationAt = performance.now();
  return snapshot;
}

function renderNetworkAtRest(status = "Weights · no input") {
  if (!state.wasm || !networkRenderer) return null;
  const pixels = new Float64Array(64);
  writeWasmInput(pixels);
  if (state.wasm._web_inspect_input() < 0) {
    throw new Error("C runtime could not inspect the resting model");
  }
  const snapshot = readLiveNetworkSnapshot();
  drawNetworkSample(ui.networkSampleCanvas, pixels);
  ui.networkSampleLabel.textContent = "—";
  ui.networkSampleCaption.textContent = "No input";
  ui.networkShape.textContent = snapshot.layerSizes.join(" → ");
  ui.networkStatus.textContent = status;
  networkRenderer.transitionMs = ACTIVATION_TRANSITION_MS;
  networkRenderer.render(snapshot, false);
  state.networkVisualizationAt = 0;
  return snapshot;
}

function showStartupError(error) {
  console.error(error);
  const message = window.location.protocol === "file:"
    ? "Open this page through the local web server, not as a file."
    : `Could not start the C / WebAssembly app: ${error.message}`;
  if (ui.runtimeStatus) {
    setBadge(ui.runtimeStatus, "Load failed", "error");
  }
  if (ui.trainingStatus) {
    ui.trainingStatus.textContent = message;
  } else if (ui.startupFallback) {
    ui.startupFallback.hidden = false;
    ui.startupFallback.textContent = message;
  }
}

function writeWasmInput(pixels) {
  // Emscripten can replace its ArrayBuffer when memory grows. Reading HEAPF64
  // for every copy ensures this view always targets the current Wasm memory.
  const offset = state.wasm._web_input_buffer() / Float64Array.BYTES_PER_ELEMENT;
  state.wasm.HEAPF64.set(pixels, offset);
}

function readWasmInput() {
  const offset = state.wasm._web_input_buffer() / Float64Array.BYTES_PER_ELEMENT;
  return Float64Array.from(state.wasm.HEAPF64.subarray(offset, offset + 64));
}

async function prepareDrawingData() {
  ui.trainingStatus.textContent = "Preparing normalized handwriting variations…";
  await nextPaint();
  const trainingSamples = createSyntheticSamples(
    SYNTHETIC_TRAINING_PER_DIGIT,
    0x31415926,
  );
  state.drawingChecks = createDrawingCheckSamples(
    DRAWING_CHECK_PER_DIGIT,
    0x27182818,
  );

  state.wasm._web_clear_synthetic_samples();
  for (let index = 0; index < trainingSamples.length; index += 1) {
    const sample = trainingSamples[index];
    writeWasmInput(sample.pixels);
    if (state.wasm._web_add_synthetic_sample(sample.label) !== 0) {
      throw new Error("C runtime could not store a handwriting sample");
    }
    if (index > 0 && index % 100 === 0) {
      ui.trainingStatus.textContent =
        `Preparing normalized handwriting variations… ${index} / ${trainingSamples.length}`;
      await nextPaint();
    }
  }
}

function removeVirtualModelFile() {
  try {
    state.wasm.FS.unlink(MODEL_PATH);
  } catch {
    // The in-memory file is optional and may not have been created yet.
  }
}

function modelShape() {
  return Array.from(
    { length: state.wasm._web_num_layers() },
    (_, layer) => state.wasm._web_layer_size(layer),
  );
}

function formatAccuracy(score, minimum) {
  const percent = score * 100;
  // A score just below the saving target can round up to it on screen.
  const roundsUpToTarget = score < minimum && Number(percent.toFixed(1)) >= minimum * 100;
  return `${percent.toFixed(roundsUpToTarget ? 2 : 1)}%`;
}

async function evaluateModel() {
  if (state.wasm._web_evaluate() !== 0) {
    throw new Error("C evaluation failed");
  }
  const testAccuracy = state.wasm._web_accuracy();
  const testLoss = state.wasm._web_loss();
  const drawing = await evaluateDrawingChecks();
  const metrics = {
    testAccuracy,
    testLoss,
    drawingAccuracy: drawing.accuracy,
    minimumClassAccuracy: drawing.minimumClassAccuracy,
  };
  if (!Object.values(metrics).every(Number.isFinite)) {
    throw new Error("Evaluation returned invalid scores");
  }

  // A low score limits saving. The trained network can still make predictions.
  const targets = [
    ["Test accuracy", testAccuracy, MINIMUM_TEST_ACCURACY],
    ["Drawing accuracy", drawing.accuracy, MINIMUM_DRAWING_ACCURACY],
    [`Accuracy for digit ${drawing.weakestDigit}`, drawing.minimumClassAccuracy,
      MINIMUM_DRAWING_CLASS_ACCURACY],
  ];
  for (const [label, score, minimum] of targets) {
    if (score < minimum) {
      const savingWarning = `${label} was ${formatAccuracy(score, minimum)}. Saving requires ${minimum * 100}%.`;
      return { metrics, savingWarning };
    }
  }
  return { metrics, savingWarning: "" };
}

function showMetrics(metrics) {
  ui.testAccuracy.textContent = formatAccuracy(metrics.testAccuracy, MINIMUM_TEST_ACCURACY);
  ui.testLoss.textContent = metrics.testLoss.toFixed(3);
  ui.drawingAccuracy.textContent = formatAccuracy(metrics.drawingAccuracy, MINIMUM_DRAWING_ACCURACY);
}

async function persistValidatedModel(metrics) {
  try {
    removeVirtualModelFile();
    const saved = state.wasm.ccall(
      "web_save_model",
      "number",
      ["string"],
      [MODEL_PATH],
    );
    if (saved !== 0) throw new Error("C could not serialize the trained model");
    const bytes = state.wasm.FS.readFile(MODEL_PATH);
    const model = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength,
    );
    await writeStoredModel({
      version: MODEL_RECORD_VERSION,
      revision: typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      savedAt: Date.now(),
      model,
      config: { ...state.currentConfig },
      metrics,
    });
    state.storageAvailable = true;
    state.storedModelLoaded = true;
    ui.storageStatus.textContent =
      "Saved in this browser profile for this site";
    return true;
  } catch (error) {
    console.warn("Could not persist the validated model", error);
    state.storageAvailable = false;
    ui.storageStatus.textContent =
      "Current tab only · browser storage unavailable";
    return false;
  } finally {
    removeVirtualModelFile();
  }
}

async function discardInvalidStoredModel(error, revision) {
  console.warn("Discarding stored model", error);
  removeVirtualModelFile();
  try {
    const removed = await deleteStoredModelRevision(revision);
    if (!removed) {
      ui.storageStatus.textContent =
        "Saved model changed in another tab · reload to inspect it";
      state.storedModelLoaded = false;
      return;
    }
  } catch (storageError) {
    console.warn("Could not delete invalid stored model", storageError);
  }
  state.storedModelLoaded = false;
  ui.storageStatus.textContent = "No saved model · a validated run will be kept locally";
}

function restoreDefaultModelAfterLoadFailure() {
  ui.architecture.value = "128,64";
  ui.epochs.value = "25";
  ui.learningRate.value = "0.05";
  updateConfigurationCopy();
  if (state.wasm._web_configure_model(128, 64, TRAINING_SEED) !== 0) {
    throw new Error("C runtime could not restore the default model");
  }
}

async function restoreStoredModel() {
  let record;
  try {
    record = await readStoredModel();
  } catch (error) {
    state.storageAvailable = false;
    ui.storageStatus.textContent = "Current tab only · browser storage unavailable";
    return false;
  }
  if (record === undefined) {
    ui.storageStatus.textContent = "No saved model · a validated run will be kept locally";
    return false;
  }
  if (!validStoredRecord(record)) {
    await discardInvalidStoredModel(
      new Error("Stored record has an invalid format"),
      record?.revision,
    );
    return false;
  }

  try {
    state.wasm.FS.writeFile(MODEL_PATH, new Uint8Array(record.model));
    const loaded = state.wasm.ccall(
      "web_load_model",
      "number",
      ["string"],
      [MODEL_PATH],
    );
    if (loaded !== 0) throw new Error("C rejected the stored model");
    const expectedShape = [
      64,
      record.config.firstHidden,
      record.config.secondHidden,
      10,
    ];
    if (modelShape().join(",") !== expectedShape.join(",")) {
      throw new Error("Stored model architecture does not match its metadata");
    }
    const { metrics, savingWarning } = await evaluateModel();
    if (savingWarning) throw new Error(savingWarning);

    const architecture = `${record.config.firstHidden},${record.config.secondHidden}`;
    if (!Array.from(ui.architecture.options).some((option) => option.value === architecture)) {
      throw new Error("Stored architecture is not offered by this interface");
    }
    ui.architecture.value = architecture;
    ui.epochs.value = String(record.config.epochs);
    ui.learningRate.value = String(record.config.learningRate);
    updateConfigurationCopy();
    state.currentConfig = { ...record.config };
    state.configured = true;
    state.modelTrained = true;
    state.storedModelLoaded = true;
    showMetrics(metrics);
    ui.trainingProgress.max = record.config.epochs;
    ui.trainingProgress.value = record.config.epochs;
    ui.epochLabel.textContent = `Saved after ${record.config.epochs} epochs`;
    setRecognitionEnabled(true);
    setBadge(ui.runtimeStatus, "Saved model loaded", "ready");
    ui.trainingStatus.textContent =
      "Loaded the last validated model stored by this browser profile.";
    const date = new Date(record.savedAt);
    ui.storageStatus.textContent = Number.isFinite(date.getTime())
      ? `Saved locally ${date.toLocaleString()}`
      : "Saved locally in this browser profile";
    renderNetworkAtRest("Saved model · weights");
    return true;
  } catch (error) {
    await discardInvalidStoredModel(error, record.revision);
    restoreDefaultModelAfterLoadFailure();
    return false;
  } finally {
    removeVirtualModelFile();
  }
}

async function initialize() {
  try {
    setupInterface();
    networkRenderer = new DenseNetworkRenderer(ui.networkCanvas);
    initializeProbabilityRows();
    bindEvents();
    updateConfigurationCopy();
    switchTab("train");
    setRecognitionEnabled(false);
    window.__enenAppStarted = true;

    if (typeof createEnenModule !== "function") {
      throw new Error("The Emscripten loader is missing; run make web");
    }
    const [wasmBinary, trainingBytes, testBytes] = await Promise.all([
      fetchBytes(WASM_URL),
      fetchBytes(TRAIN_DATA_URL),
      fetchBytes(TEST_DATA_URL),
    ]);
    const wasm = await withTimeout(
      createEnenModule({
        locateFile: (path) => new URL(path, window.location.href).href,
        printErr: (message) => console.error(`[C/Wasm] ${message}`),
        wasmBinary,
      }),
      "The C / WebAssembly runtime did not start within 15 seconds",
    );
    state.wasm = wasm;
    wasm.FS.writeFile(TRAIN_DATA_PATH, trainingBytes);
    wasm.FS.writeFile(TEST_DATA_PATH, testBytes);

    const initialized = wasm.ccall(
      "web_initialize",
      "number",
      ["string", "string"],
      [TRAIN_DATA_PATH, TEST_DATA_PATH],
    );
    if (initialized !== 0) {
      throw new Error("C runtime rejected the bundled digit data");
    }
    await prepareDrawingData();

    const total = wasm._web_training_samples() + wasm._web_synthetic_samples();
    state.readyForTraining = true;
    setBadge(ui.runtimeStatus, "Checking local model");
    ui.trainingStatus.textContent = "Checking this browser for its last validated model…";
    const restored = await restoreStoredModel();
    if (!restored) {
      state.currentConfig = null;
      state.configured = false;
      state.modelTrained = false;
      setRecognitionEnabled(false);
      setBadge(ui.runtimeStatus, "C / Wasm ready", "ready");
      ui.trainingStatus.textContent =
        `Ready to train on ${total.toLocaleString()} normalized examples.`;
      ui.trainingProgress.value = 0;
      ui.epochLabel.textContent = `0 / ${ui.epochs.value} epochs`;
      renderNetworkAtRest("Fresh model · weights");
    }
    ui.trainButton.textContent = restored ? "Train a new model" : "Train model";
    setSetupControlsDisabled(false);
  } catch (error) {
    showStartupError(error);
  }
}

function configurationMatches(config) {
  return state.currentConfig &&
    state.currentConfig.firstHidden === config.firstHidden &&
    state.currentConfig.secondHidden === config.secondHidden;
}

function resetTrainingPresentation(config) {
  ui.trainingProgress.max = config.epochs;
  ui.trainingProgress.value = 0;
  ui.trainingProgress.setAttribute(
    "aria-label",
    `Training progress for ${config.epochs} epochs`,
  );
  ui.epochLabel.textContent = `0 / ${config.epochs} epochs`;
  ui.networkShape.textContent =
    `64 → ${config.firstHidden} → ${config.secondHidden} → 10`;
  ui.layerSummary.textContent =
    `64 → ${config.firstHidden} → ${config.secondHidden} → 10`;
  ui.networkSampleLabel.textContent = "—";
  ui.networkSampleCaption.textContent = "Waiting for the first C update";
  ui.visualizationStatus.textContent = "Starting the first training batch…";
  ui.completionActions.hidden = true;
  ui.goRecognizeButton.hidden = false;
  ui.pauseAnimationButton.hidden = false;
  ui.skipAnimationButton.hidden = false;
  ui.pauseAnimationButton.setAttribute("aria-pressed", "false");
  ui.pauseAnimationButton.textContent = "Pause animation";
  ui.pauseAnimationButton.disabled = false;
  ui.skipAnimationButton.disabled = false;
  ui.skipAnimationButton.textContent = "Finish without animation";
  state.animationPaused = false;
  state.skipAnimation = false;
  resetMetrics();
}

function configureSelectedModel({ announce = true } = {}) {
  if (!state.wasm || state.training || !state.readyForTraining) return false;
  const config = selectedConfiguration();
  const seed = state.nextSeed++;
  if (state.wasm._web_configure_model(
    config.firstHidden,
    config.secondHidden,
    seed,
  ) !== 0) {
    throw new Error("C runtime could not create the selected architecture");
  }
  const actualShape = Array.from(
    { length: state.wasm._web_num_layers() },
    (_, layer) => state.wasm._web_layer_size(layer),
  );
  const expectedShape = [64, config.firstHidden, config.secondHidden, 10];
  if (actualShape.join(",") !== expectedShape.join(",")) {
    throw new Error("C runtime created a different architecture than requested");
  }
  state.currentConfig = { ...config, seed };
  state.configured = true;
  state.modelTrained = false;
  setRecognitionEnabled(false);
  clearDrawing();
  resetTrainingPresentation(config);
  setBadge(ui.runtimeStatus, "Fresh C model", "ready");
  setBadge(ui.modelStatus, "Fresh weights");
  ui.storageStatus.textContent = state.storedModelLoaded
    ? "Fresh model in this tab · the last validated model remains saved"
    : "Fresh model · it will be saved only after validation";
  if (announce) {
    ui.trainingStatus.textContent =
      `Fresh ${actualShape.join(" → ")} model created with seed ${seed}.`;
  }
  return true;
}

function createFreshModel() {
  try {
    configureSelectedModel();
  } catch (error) {
    console.error(error);
    setBadge(ui.runtimeStatus, "Model failed", "error");
    ui.trainingStatus.textContent = error.message;
  }
}

async function trainModel(event) {
  event?.preventDefault();
  if (!state.wasm || state.training || !state.readyForTraining) return;
  const config = selectedConfiguration();
  try {
    if (!state.configured || state.modelTrained || !configurationMatches(config)) {
      configureSelectedModel({ announce: false });
    }
  } catch (error) {
    console.error(error);
    setBadge(ui.runtimeStatus, "Model failed", "error");
    ui.trainingStatus.textContent = error.message;
    return;
  }
  state.training = true;
  setSetupControlsDisabled(true);
  setRecognitionEnabled(false);
  resetTrainingPresentation(config);
  showTrainingStage(true);
  setBadge(ui.runtimeStatus, "Training in C");
  ui.trainingAnnouncement.textContent =
    `Training started for ${config.epochs} epochs.`;
  await nextPaint();
  ui.trainingStageTitle.focus();

  try {
    state.currentConfig = { ...state.currentConfig, ...config };
    const totalSamples =
      state.wasm._web_training_samples() + state.wasm._web_synthetic_samples();
    renderTrainingSnapshot(true, false);
    ui.visualizationStatus.textContent =
      "Fresh weights responding to the first real training example";
    let nextVisualizationAt = performance.now() + VISUALIZATION_INTERVAL_MS;
    let lastAnnouncedEpoch = -1;

    while (state.wasm._web_epochs_trained() < config.epochs) {
      const fast = state.skipAnimation || state.reducedMotion;
      const batchSize = fast ? FAST_TRAINING_BATCH_SIZE : TRAINING_BATCH_SIZE;
      const processed = state.wasm._web_train_batch(batchSize, config.learningRate);
      if (processed <= 0) {
        const epoch = state.wasm._web_epochs_trained() + 1;
        throw new Error(`C training failed during epoch ${epoch}`);
      }

      const completed = state.wasm._web_epochs_trained();
      const position = state.wasm._web_epoch_position();
      const partial = position / totalSamples;
      ui.trainingProgress.value = Math.min(config.epochs, completed + partial);
      ui.epochLabel.textContent = `${completed} / ${config.epochs} epochs`;
      ui.visualizationStatus.textContent = completed < config.epochs
        ? `C is training epoch ${completed + 1} · ${position.toLocaleString()} / ${totalSamples.toLocaleString()} examples`
        : "Training updates complete · preparing final checks";

      const now = performance.now();
      if (!state.animationPaused && !fast && now >= nextVisualizationAt) {
        renderTrainingSnapshot(false, true);
        nextVisualizationAt = now + VISUALIZATION_INTERVAL_MS;
      }
      if (completed !== lastAnnouncedEpoch &&
          (completed === 1 || completed % 5 === 0 || completed === config.epochs)) {
        ui.trainingAnnouncement.textContent =
          `${completed} of ${config.epochs} training epochs complete.`;
        lastAnnouncedEpoch = completed;
      }

      if (!fast || position === 0) await nextPaint();
    }

    state.modelTrained = true;
    renderTrainingSnapshot(false, !state.skipAnimation && !state.reducedMotion);
    ui.trainingProgress.value = config.epochs;
    ui.epochLabel.textContent = `${config.epochs} / ${config.epochs} epochs`;
    ui.visualizationStatus.textContent = "Running the final held-out checks…";
    ui.trainingAnnouncement.textContent = "Training updates complete. Running final checks.";
    await nextPaint();
    const { metrics, savingWarning } = await evaluateModel();
    showMetrics(metrics);
    setRecognitionEnabled(true, savingWarning);
    if (state.hasInk) recognizeDrawing();
    if (savingWarning) {
      ui.storageStatus.textContent = state.storedModelLoaded
        ? "This tab only · previous saved model kept"
        : "This tab only · model below saving target";
    } else {
      await persistValidatedModel({ ...metrics, epochs: config.epochs });
    }
    setBadge(ui.runtimeStatus, "Model trained", "ready");
    const message = savingWarning
      ? `Ready to draw. ${savingWarning}`
      : "Training complete. All checks passed. You can draw now.";
    ui.visualizationStatus.textContent = message;
    ui.trainingAnnouncement.textContent = message;
    ui.completionActions.hidden = false;
  } catch (error) {
    console.error(error);
    state.modelTrained = true;
    setRecognitionEnabled(false);
    setBadge(ui.runtimeStatus, "Training failed", "error");
    setBadge(ui.modelStatus, "Not ready", "error");
    setBadge(ui.recognitionModelStatus, "Not ready", "error");
    ui.canvasMessage.textContent = "Training failed. Return to Train and try again.";
    ui.predictionConfidence.textContent = "No trained model available.";
    ui.visualizationStatus.textContent = error.message;
    ui.trainingAnnouncement.textContent = error.message;
    ui.goRecognizeButton.hidden = true;
    ui.completionActions.hidden = false;
  } finally {
    state.training = false;
    ui.pauseAnimationButton.hidden = true;
    ui.skipAnimationButton.hidden = true;
    setSetupControlsDisabled(false);
  }
}

async function evaluateDrawingChecks() {
  let correct = 0;
  const classCorrect = new Uint16Array(10);
  const classTotal = new Uint16Array(10);
  for (let index = 0; index < state.drawingChecks.length; index += 1) {
    const sample = state.drawingChecks[index];
    writeWasmInput(sample.pixels);
    const prediction = state.wasm._web_predict();
    if (prediction < 0) throw new Error("C drawing evaluation failed");
    const sampleCorrect = prediction === sample.label;
    correct += sampleCorrect;
    classCorrect[sample.label] += sampleCorrect;
    classTotal[sample.label] += 1;
    if (index > 0 && index % 40 === 0) {
      await nextPaint();
    }
  }
  const classAccuracies = Array.from(
    classCorrect,
    (count, digit) => count / classTotal[digit],
  );
  const minimumClassAccuracy = Math.min(...classAccuracies);
  return {
    accuracy: correct / state.drawingChecks.length,
    minimumClassAccuracy,
    weakestDigit: classAccuracies.indexOf(minimumClassAccuracy),
  };
}

function recognizeDrawing(announce = false) {
  if (!state.modelReady || !state.hasInk) {
    resetPrediction();
    return;
  }
  const pixels = canvasToPixels(drawingMemoryCanvas);
  if (!pixels) {
    setCanvasInkState(false);
    if (state.wasm && !state.training) {
      renderNetworkAtRest("Trained weights · no input");
    }
    resetPrediction();
    if (announce) ui.predictionAnnouncement.textContent = "Canvas empty.";
    return;
  }
  writeWasmInput(pixels);
  const prediction = state.wasm._web_predict();
  if (prediction < 0) {
    return;
  }
  const probabilities = Array.from(
    { length: 10 },
    (_, digit) => state.wasm._web_probability(digit),
  );
  const confidence = probabilities[prediction];
  ui.predictionDigit.textContent = String(prediction);
  ui.predictionConfidence.textContent = `${(confidence * 100).toFixed(1)}% confidence`;
  if (announce) {
    ui.predictionAnnouncement.textContent =
      `Predicted ${prediction} with ${(confidence * 100).toFixed(1)} percent confidence.`;
  }

  document.querySelectorAll(".probability-row").forEach((row, digit) => {
    const probability = probabilities[digit];
    row.classList.toggle("is-winner", digit === prediction);
    row.querySelector(".probability-track span").style.width = `${probability * 100}%`;
    row.querySelector(".probability-value").textContent = `${Math.round(probability * 100)}%`;
  });

  const now = performance.now();
  if (announce ||
      now - state.networkVisualizationAt >=
        RECOGNITION_VISUALIZATION_INTERVAL_MS) {
    try {
      renderRecognitionSnapshot(pixels);
    } catch (error) {
      console.error(error);
      ui.networkStatus.textContent =
        `Activation view unavailable: ${error.message}`;
    }
  }
}

function queueRecognition(announce = false) {
  state.announcePrediction ||= announce;
  if (state.recognitionFrame) return;
  state.recognitionFrame = requestAnimationFrame(() => {
    state.recognitionFrame = 0;
    const shouldAnnounce = state.announcePrediction;
    state.announcePrediction = false;
    recognizeDrawing(shouldAnnounce);
  });
}

function resetPrediction() {
  ui.predictionDigit.textContent = "—";
  ui.predictionConfidence.textContent = state.modelReady
    ? "Draw a digit to begin."
    : (state.training ? "Training in progress." : "Train the model first.");
  ui.predictionAnnouncement.textContent = "";
  document.querySelectorAll(".probability-row").forEach((row) => {
    row.classList.remove("is-winner");
    row.querySelector(".probability-track span").style.width = "0%";
    row.querySelector(".probability-value").textContent = "0%";
  });
}

function drawingPoint(event) {
  const bounds = ui.drawingCanvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left) * (ui.drawingCanvas.width / bounds.width);
  const y = (event.clientY - bounds.top) * (ui.drawingCanvas.height / bounds.height);
  return {
    x: Math.max(0, Math.min(ui.drawingCanvas.width, x)),
    y: Math.max(0, Math.min(ui.drawingCanvas.height, y)),
  };
}

function strokeDrawingSegment(from, to) {
  applyDrawingTool(state.strokeTool);
  drawingContext.beginPath();
  drawingContext.moveTo(from.x, from.y);
  drawingContext.lineTo(to.x, to.y);
  drawingContext.stroke();
  drawingMemoryContext.beginPath();
  drawingMemoryContext.moveTo(
    from.x + DRAWING_MEMORY_PADDING,
    from.y + DRAWING_MEMORY_PADDING,
  );
  drawingMemoryContext.lineTo(
    to.x + DRAWING_MEMORY_PADDING,
    to.y + DRAWING_MEMORY_PADDING,
  );
  drawingMemoryContext.stroke();
}

function drawingMemoryHasInk() {
  const alpha = drawingMemoryContext.getImageData(
    0,
    0,
    drawingMemoryCanvas.width,
    drawingMemoryCanvas.height,
  ).data;
  for (let index = 3; index < alpha.length; index += 4) {
    if (alpha[index] > 10) return true;
  }
  return false;
}

function beginDrawing(event) {
  if (!state.modelReady || state.drawing ||
      (event.button !== undefined && event.button !== 0)) return;
  event.preventDefault();
  state.drawing = true;
  state.activePointerId = event.pointerId;
  state.strokeTool = state.drawingTool;
  if (state.strokeTool === "draw") setCanvasInkState(true);
  ui.drawingCanvas.setPointerCapture?.(event.pointerId);
  const point = drawingPoint(event);
  state.lastDrawingPoint = point;
  strokeDrawingSegment(point, { x: point.x + 0.01, y: point.y + 0.01 });
  queueRecognition();
}

function continueDrawing(event) {
  if (!state.drawing || event.pointerId !== state.activePointerId) return;
  event.preventDefault();
  const coalesced = event.getCoalescedEvents?.();
  const events = coalesced?.length ? coalesced : [event];
  for (const currentEvent of events) {
    const point = drawingPoint(currentEvent);
    strokeDrawingSegment(state.lastDrawingPoint, point);
    state.lastDrawingPoint = point;
  }
  queueRecognition();
}

function endDrawing(event) {
  if (!state.drawing || event.pointerId !== state.activePointerId) return;
  const finishedTool = state.strokeTool;
  state.drawing = false;
  state.activePointerId = null;
  state.lastDrawingPoint = null;
  if (event.pointerId !== undefined) {
    ui.drawingCanvas.releasePointerCapture?.(event.pointerId);
  }
  applyDrawingTool();
  if (finishedTool === "erase") {
    const hasInk = drawingMemoryHasInk();
    setCanvasInkState(hasInk);
    if (!hasInk) {
      cancelAnimationFrame(state.recognitionFrame);
      state.recognitionFrame = 0;
      state.announcePrediction = false;
      setDrawingTool("draw");
      renderNetworkAtRest("Trained weights · no input");
      resetPrediction();
      ui.predictionAnnouncement.textContent = "Canvas empty.";
      return;
    }
  }
  queueRecognition(true);
}

function clearDrawing({ announce = false } = {}) {
  if (state.activePointerId !== null) {
    try {
      ui.drawingCanvas.releasePointerCapture?.(state.activePointerId);
    } catch {
      // Pointer capture may already have ended.
    }
  }
  state.drawing = false;
  state.activePointerId = null;
  state.lastDrawingPoint = null;
  cancelAnimationFrame(state.recognitionFrame);
  state.recognitionFrame = 0;
  state.announcePrediction = false;
  drawingContext.clearRect(0, 0, ui.drawingCanvas.width, ui.drawingCanvas.height);
  drawingMemoryContext.clearRect(
    0,
    0,
    drawingMemoryCanvas.width,
    drawingMemoryCanvas.height,
  );
  setCanvasInkState(false);
  setDrawingTool("draw");
  if (state.wasm && !state.training) {
    renderNetworkAtRest(state.modelReady ? "Trained weights · no input" : "Fresh weights · no input");
  }
  resetPrediction();
  if (announce) ui.predictionAnnouncement.textContent = "Canvas cleared.";
}

function drawExample() {
  if (!state.modelReady) return;
  setDrawingTool("draw");
  const digit = state.exampleIndex % 10;
  const random = new SeededRandom(0x5f3759df + state.exampleIndex * 97);
  state.exampleIndex += 1;
  renderSyntheticDigit(ui.drawingCanvas, digit, random, true);
  drawingMemoryContext.clearRect(
    0,
    0,
    drawingMemoryCanvas.width,
    drawingMemoryCanvas.height,
  );
  drawingMemoryContext.drawImage(
    ui.drawingCanvas,
    DRAWING_MEMORY_PADDING,
    DRAWING_MEMORY_PADDING,
  );
  setCanvasInkState(true);
  recognizeDrawing(true);
}

async function loadSource() {
  if (state.sourceLoaded || state.sourceLoading) return;
  state.sourceLoading = true;
  ui.sourceStatus.textContent = "Loading the canonical nn.c implementation…";
  try {
    const bytes = await fetchBytes(SOURCE_URL);
    const source = new TextDecoder().decode(bytes);
    ui.sourceCode.replaceChildren(highlightCSource(source));
    const lines = source.endsWith("\n")
      ? source.slice(0, -1).split("\n").length
      : source.split("\n").length;
    ui.sourceStatus.textContent =
      `nn.c · ${lines.toLocaleString()} lines · shown in full`;
    state.sourceLoaded = true;
  } catch (error) {
    console.error(error);
    ui.sourceCode.textContent = "Could not load nn.c.";
    ui.sourceStatus.textContent = error.message;
  } finally {
    state.sourceLoading = false;
  }
}

function openSourceDialog() {
  if (!ui.sourceDialog.open) ui.sourceDialog.showModal();
  void loadSource();
}

function toggleAnimationPause() {
  if (!state.training || state.skipAnimation) return;
  state.animationPaused = !state.animationPaused;
  ui.pauseAnimationButton.setAttribute(
    "aria-pressed",
    String(state.animationPaused),
  );
  ui.pauseAnimationButton.textContent = state.animationPaused
    ? "Resume animation"
    : "Pause animation";
  if (state.animationPaused) {
    networkRenderer?.freeze();
    ui.trainingAnnouncement.textContent =
      "Visualization paused. C training is still continuing.";
  } else {
    ui.trainingAnnouncement.textContent = "Visualization resumed.";
  }
}

function finishWithoutAnimation() {
  if (!state.training) return;
  state.skipAnimation = true;
  state.animationPaused = false;
  networkRenderer?.freeze();
  ui.pauseAnimationButton.disabled = true;
  ui.skipAnimationButton.disabled = true;
  ui.skipAnimationButton.textContent = "Finishing full training…";
  ui.trainingAnnouncement.textContent =
    "Animation stopped. All selected epochs and checks will still finish.";
}

function showConfiguration() {
  if (state.training) return;
  showTrainingStage(false);
  switchTab("train");
  ui.trainButton.textContent = "Train model";
  ui.trainingStatus.textContent = state.modelReady
    ? "You can keep drawing with this model until you reset the weights or start a new run."
    : "Adjust the recipe, then train a fresh C model.";
  setSetupControlsDisabled(false);
  ui.architecture.focus();
}

function bindEvents() {
  for (const tab of [ui.trainTab, ui.recognizeTab]) {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    tab.addEventListener("keydown", handleTabKeydown);
  }
  ui.brand.addEventListener("click", (event) => {
    event.preventDefault();
    switchTab("train", true);
  });
  ui.sourceButton.addEventListener("click", openSourceDialog);
  ui.sourceCloseButton.addEventListener("click", () => ui.sourceDialog.close());
  ui.modelOptions.addEventListener("submit", (event) => void trainModel(event));
  ui.newModelButton.addEventListener("click", createFreshModel);
  ui.architecture.addEventListener("change", updateConfigurationCopy);
  ui.epochs.addEventListener("input", updateConfigurationCopy);
  ui.learningRate.addEventListener("change", updateConfigurationCopy);
  ui.pauseAnimationButton.addEventListener("click", toggleAnimationPause);
  ui.skipAnimationButton.addEventListener("click", finishWithoutAnimation);
  ui.configureAgainButton.addEventListener("click", showConfiguration);
  ui.goRecognizeButton.addEventListener("click", () => switchTab("recognize", true));
  ui.drawToolButton.addEventListener("click", () => setDrawingTool("draw"));
  ui.eraserToolButton.addEventListener("click", () => setDrawingTool("erase"));
  ui.clearButton.addEventListener("click", () => clearDrawing({ announce: true }));
  ui.exampleButton.addEventListener("click", drawExample);
  ui.drawingCanvas.addEventListener("pointerdown", beginDrawing);
  ui.drawingCanvas.addEventListener("pointermove", continueDrawing);
  ui.drawingCanvas.addEventListener("pointerup", endDrawing);
  ui.drawingCanvas.addEventListener("pointercancel", endDrawing);
}

function nextPaint() {
  return new Promise((resolve) => {
    let finished = false;
    let frame = 0;
    const finish = () => {
      if (finished) return;
      finished = true;
      clearTimeout(timeout);
      if (frame) cancelAnimationFrame(frame);
      resolve();
    };
    const timeout = setTimeout(finish, 32);
    if (typeof requestAnimationFrame === "function") {
      frame = requestAnimationFrame(finish);
    }
  });
}

void initialize();
