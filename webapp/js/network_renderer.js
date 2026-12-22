"use strict";

const ACTIVATION_TRANSITION_MS = 320;

function layerPositions(layerSizes, width, height) {
  const left = 34;
  const right = 48;
  const top = 28;
  const bottom = 20;
  return layerSizes.map((size, layer) => {
    const x = layerSizes.length === 1
      ? width / 2
      : left + (width - left - right) * layer / (layerSizes.length - 1);
    const span = Math.max(1, height - top - bottom);
    return Array.from({ length: size }, (_, node) => ({
      x,
      y: top + span * (node + 0.5) / size,
    }));
  });
}

class DenseNetworkRenderer {
  constructor(canvas, { transitionMs = ACTIVATION_TRANSITION_MS } = {}) {
    this.canvas = canvas;
    this.transitionMs = transitionMs;
    this.context = canvas.getContext("2d");
    if (!this.context) {
      throw new Error("This browser could not create the network canvas");
    }
    this.connectionCanvas = document.createElement("canvas");
    this.snapshot = null;
    this.previousActivations = null;
    this.frame = 0;
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.renderCount = 0;
    this.resizeObserver = typeof ResizeObserver === "function"
      ? new ResizeObserver(() => this.redraw())
      : null;
    this.resizeObserver?.observe(canvas);
  }

  ensureSize() {
    const bounds = this.canvas.getBoundingClientRect();
    const width = bounds.width > 0 ? Math.round(bounds.width) : 960;
    const height = bounds.height > 0 ? Math.round(bounds.height) : 440;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const backingWidth = Math.round(width * dpr);
    const backingHeight = Math.round(height * dpr);
    const changed = this.canvas.width !== backingWidth ||
      this.canvas.height !== backingHeight;
    if (changed) {
      this.canvas.width = backingWidth;
      this.canvas.height = backingHeight;
      this.connectionCanvas.width = backingWidth;
      this.connectionCanvas.height = backingHeight;
    }
    this.width = width;
    this.height = height;
    this.dpr = dpr;
    return changed;
  }

  /* Draw every weight as a line: blue for positive, red for negative, darker
   * for a larger magnitude relative to its own layer. Strong weights between
   * two active neurons get a second, heavier line.
   *
   * Grouping lines into four opacity levels per sign needs only a few strokes
   * per layer instead of one for each of thousands of weights. */
  buildConnections() {
    if (!this.snapshot) return;
    const context = this.connectionCanvas.getContext("2d");
    const { layerSizes, weights, activations } = this.snapshot;
    const positions = layerPositions(layerSizes, this.width, this.height);
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, this.connectionCanvas.width, this.connectionCanvas.height);
    context.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    context.lineWidth = 0.55;

    let activationOffset = 0;
    for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
      const currentSize = layerSizes[layer];
      const nextSize = layerSizes[layer + 1];
      const matrix = weights[layer];
      const nextActivationOffset = activationOffset + currentSize;
      let maximum = 0;
      for (const weight of matrix) maximum = Math.max(maximum, Math.abs(weight));
      maximum ||= 1;

      const paths = Array.from({ length: 8 }, () => new Path2D());
      const activePositive = new Path2D();
      const activeNegative = new Path2D();
      for (let input = 0; input < currentSize; input += 1) {
        const from = positions[layer][input];
        const sourceActivation = activations[activationOffset + input];
        for (let output = 0; output < nextSize; output += 1) {
          const to = positions[layer + 1][output];
          const weight = matrix[input * nextSize + output];
          const relative = Math.min(0.999, Math.abs(weight) / maximum);
          const bucket = Math.min(3, Math.floor(relative * 4));
          const sign = weight < 0 ? 1 : 0;
          const path = paths[sign * 4 + bucket];
          path.moveTo(from.x, from.y);
          path.lineTo(to.x, to.y);

          const targetActivation = activations[nextActivationOffset + output];
          const activity = Math.sqrt(sourceActivation * targetActivation) * relative;
          if (activity > 0.38) {
            const activePath = weight < 0 ? activeNegative : activePositive;
            activePath.moveTo(from.x, from.y);
            activePath.lineTo(to.x, to.y);
          }
        }
      }
      for (let bucket = 0; bucket < 4; bucket += 1) {
        const alpha = 0.014 + bucket * 0.012;
        context.strokeStyle = `rgba(35, 79, 108, ${alpha})`;
        context.stroke(paths[bucket]);
        context.strokeStyle = `rgba(143, 66, 52, ${alpha})`;
        context.stroke(paths[4 + bucket]);
      }
      context.lineWidth = 0.8;
      context.strokeStyle = "rgba(35, 79, 108, 0.13)";
      context.stroke(activePositive);
      context.strokeStyle = "rgba(143, 66, 52, 0.12)";
      context.stroke(activeNegative);
      activationOffset = nextActivationOffset;
    }
  }

  /* Neurons grow and darken with activation. progress fades from the previous
   * snapshot to the current one. */
  draw(progress = 1) {
    if (!this.snapshot || !this.context) return;
    const { layerSizes, activations, label } = this.snapshot;
    const previous = this.previousActivations?.length === activations.length
      ? this.previousActivations
      : activations;
    const positions = layerPositions(layerSizes, this.width, this.height);
    const context = this.context;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = "#f3f3ef";
    context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    context.drawImage(this.connectionCanvas, 0, 0);
    context.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    context.font = "700 9px ui-monospace, SFMono-Regular, monospace";
    context.textAlign = "center";
    context.fillStyle = "#555b5e";
    const layerNames = ["INPUT", "HIDDEN 1", "HIDDEN 2", "OUTPUT"];
    for (let layer = 0; layer < layerSizes.length; layer += 1) {
      context.fillText(
        `${layerNames[layer] || `LAYER ${layer}`} · ${layerSizes[layer]}`,
        positions[layer][0].x,
        12,
      );
    }

    const eased = 1 - (1 - progress) ** 3;
    let offset = 0;
    for (let layer = 0; layer < layerSizes.length; layer += 1) {
      const size = layerSizes[layer];
      const spacing = (this.height - 48) / size;
      const baseRadius = Math.max(0.55, Math.min(2.6, spacing * 0.3));
      for (let node = 0; node < size; node += 1) {
        const index = offset + node;
        const activation = previous[index] +
          (activations[index] - previous[index]) * eased;
        const { x, y } = positions[layer][node];
        const radius = baseRadius + Math.min(1.9, activation * 1.75);

        context.beginPath();
        context.fillStyle = `rgba(22, 58, 82, ${0.14 + activation * 0.86})`;
        context.arc(x, y, radius, 0, Math.PI * 2);
        context.fill();
      }
      offset += size;
    }

    const outputLayer = layerSizes.length - 1;
    const outputOffset = activations.length - layerSizes[outputLayer];
    let predicted = 0;
    for (let digit = 1; digit < layerSizes[outputLayer]; digit += 1) {
      if (activations[outputOffset + digit] > activations[outputOffset + predicted]) {
        predicted = digit;
      }
    }
    context.font = "700 9px ui-monospace, SFMono-Regular, monospace";
    context.textAlign = "left";
    for (let digit = 0; digit < layerSizes[outputLayer]; digit += 1) {
      const point = positions[outputLayer][digit];
      context.fillStyle = digit === predicted ? "#111820" : "#6a6f72";
      context.fillText(String(digit), point.x + 8, point.y + 3);
      if (digit === label || digit === predicted) {
        context.beginPath();
        context.lineWidth = digit === predicted ? 1.6 : 1;
        context.strokeStyle = digit === predicted ? "#173f5b" : "#8f4234";
        context.arc(point.x, point.y, 5.2, 0, Math.PI * 2);
        context.stroke();
      }
    }
  }

  render(snapshot, animate = true) {
    cancelAnimationFrame(this.frame);
    this.previousActivations = this.snapshot?.activations || snapshot.activations;
    this.snapshot = snapshot;
    this.ensureSize();
    this.buildConnections();
    this.renderCount += 1;
    this.canvas.dataset.renderCount = String(this.renderCount);
    this.canvas.dataset.activationVersion = String(snapshot.version);

    if (!animate) {
      this.draw(1);
      this.previousActivations = snapshot.activations;
      return;
    }
    const started = performance.now();
    const step = (now) => {
      const progress = Math.min(1, (now - started) / this.transitionMs);
      this.draw(progress);
      if (progress < 1) this.frame = requestAnimationFrame(step);
      else this.previousActivations = snapshot.activations;
    };
    this.frame = requestAnimationFrame(step);
  }

  redraw() {
    if (!this.snapshot) return;
    const changed = this.ensureSize();
    if (changed) this.buildConnections();
    this.draw(1);
  }

  freeze() {
    cancelAnimationFrame(this.frame);
    this.draw(1);
  }

  clear() {
    cancelAnimationFrame(this.frame);
    this.snapshot = null;
    this.previousActivations = null;
    this.renderCount = 0;
    this.ensureSize();
    this.context.setTransform(1, 0, 0, 1, 0, 0);
    this.context.fillStyle = "#f3f3ef";
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.canvas.dataset.renderCount = "0";
    delete this.canvas.dataset.activationVersion;
  }
}

function drawNetworkSample(canvas, pixels) {
  const context = canvas.getContext("2d");
  if (!context) throw new Error("This browser could not create the sample canvas");
  const cellWidth = canvas.width / 8;
  const cellHeight = canvas.height / 8;
  context.fillStyle = "#f4f4f0";
  context.fillRect(0, 0, canvas.width, canvas.height);
  for (let row = 0; row < 8; row += 1) {
    for (let column = 0; column < 8; column += 1) {
      const value = Math.max(0, Math.min(1, pixels[row * 8 + column]));
      context.fillStyle = `rgba(24, 55, 78, ${0.04 + value * 0.96})`;
      context.fillRect(
        column * cellWidth + 1,
        row * cellHeight + 1,
        Math.max(1, cellWidth - 2),
        Math.max(1, cellHeight - 2),
      );
    }
  }
}
