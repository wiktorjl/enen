"use strict";

function canvasToPixels(canvas) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const width = canvas.width;
  const height = canvas.height;
  const image = context.getImageData(0, 0, width, height);
  let left = width;
  let right = -1;
  let top = height;
  let bottom = -1;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (image.data[(y * width + x) * 4 + 3] > 10) {
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    }
  }
  if (right < left || bottom < top) {
    return null;
  }

  // Crop the full in-memory ink bounds and place them at the center of the
  // normalization raster. Position on the drawing surface therefore cannot
  // become a position offset in the 8x8 model input. The raster is 80x80, ten
  // pixels per model input, and the digit fits a 64x64 box inside it.
  const sourceWidth = right - left + 1;
  const sourceHeight = bottom - top + 1;
  const scale = Math.min(64 / sourceWidth, 64 / sourceHeight);
  const targetWidth = sourceWidth * scale;
  const targetHeight = sourceHeight * scale;

  const targetLeft = (80 - targetWidth) / 2;
  const targetTop = (80 - targetHeight) / 2;
  const normalized = new Float64Array(80 * 80);
  for (let targetY = 0; targetY < 80; targetY += 1) {
    const relativeY = (targetY + 0.5 - targetTop) / targetHeight;
    if (relativeY < 0 || relativeY >= 1) continue;
    const sourceY = top + relativeY * sourceHeight - 0.5;
    for (let targetX = 0; targetX < 80; targetX += 1) {
      const relativeX = (targetX + 0.5 - targetLeft) / targetWidth;
      if (relativeX < 0 || relativeX >= 1) continue;
      const sourceX = left + relativeX * sourceWidth - 0.5;
      normalized[targetY * 80 + targetX] = sampleAlpha(
        image.data,
        width,
        height,
        sourceX,
        sourceY,
      );
    }
  }

  const pixels = new Float64Array(64);
  for (let row = 0; row < 8; row += 1) {
    for (let column = 0; column < 8; column += 1) {
      let alpha = 0;
      for (let y = 0; y < 10; y += 1) {
        for (let x = 0; x < 10; x += 1) {
          const pixel = (row * 10 + y) * 80 + column * 10 + x;
          alpha += normalized[pixel];
        }
      }
      // Each cell sums 100 alpha values. Dividing by 74 instead brightens thin
      // strokes: a cell is fully on once ink covers about three quarters of it.
      pixels[row * 8 + column] = Math.min(1, alpha / 74);
    }
  }
  return pixels;
}

function sampleAlpha(rgba, width, height, x, y) {
  const left = Math.floor(x);
  const top = Math.floor(y);
  const fractionX = x - left;
  const fractionY = y - top;
  let alpha = 0;
  for (let yStep = 0; yStep <= 1; yStep += 1) {
    const sourceY = top + yStep;
    if (sourceY < 0 || sourceY >= height) continue;
    const weightY = yStep === 0 ? 1 - fractionY : fractionY;
    for (let xStep = 0; xStep <= 1; xStep += 1) {
      const sourceX = left + xStep;
      if (sourceX < 0 || sourceX >= width) continue;
      const weightX = xStep === 0 ? 1 - fractionX : fractionX;
      alpha += rgba[(sourceY * width + sourceX) * 4 + 3] / 255 *
        weightX * weightY;
    }
  }
  return alpha;
}
