"use strict";

class SeededRandom {
  constructor(seed) {
    this.seed = seed >>> 0;
  }

  next() {
    let value = this.seed;
    value ^= value << 13;
    value ^= value >>> 17;
    value ^= value << 5;
    this.seed = value >>> 0;
    return this.seed / 4294967296;
  }
}

/* Pen strokes for generated training digits and the example button. */
function drawVectorDigit(context, digit) {
  context.beginPath();
  switch (digit) {
    case 0:
      context.ellipse(0, 0, 20, 30, 0, 0, Math.PI * 2);
      break;
    case 1:
      context.moveTo(-12, -20);
      context.lineTo(0, -30);
      context.lineTo(0, 29);
      context.moveTo(-13, 29);
      context.lineTo(14, 29);
      break;
    case 2:
      context.moveTo(-20, -20);
      context.bezierCurveTo(-8, -35, 21, -33, 22, -14);
      context.bezierCurveTo(23, -2, 6, 9, -20, 29);
      context.lineTo(23, 29);
      break;
    case 3:
      context.moveTo(-20, -24);
      context.bezierCurveTo(-3, -34, 22, -31, 22, -12);
      context.bezierCurveTo(22, -2, 9, 2, -5, 3);
      context.bezierCurveTo(9, 3, 24, 9, 23, 21);
      context.bezierCurveTo(21, 34, -5, 35, -21, 26);
      break;
    case 4:
      context.moveTo(15, 30);
      context.lineTo(15, -30);
      context.moveTo(15, -26);
      context.lineTo(-22, 12);
      context.lineTo(25, 12);
      break;
    case 5:
      context.moveTo(20, -29);
      context.lineTo(-18, -29);
      context.lineTo(-20, -3);
      context.bezierCurveTo(-3, -9, 21, -7, 22, 13);
      context.bezierCurveTo(23, 34, -7, 36, -22, 25);
      break;
    case 6:
      context.moveTo(17, -27);
      context.bezierCurveTo(-10, -34, -23, -5, -20, 17);
      context.bezierCurveTo(-18, 36, 18, 37, 22, 15);
      context.bezierCurveTo(24, -3, -8, -7, -19, 8);
      break;
    case 7:
      context.moveTo(-22, -29);
      context.lineTo(23, -29);
      context.lineTo(-4, 31);
      break;
    case 8:
      context.ellipse(0, -15, 17, 16, 0, 0, Math.PI * 2);
      context.moveTo(21, 15);
      context.ellipse(0, 15, 21, 18, 0, 0, Math.PI * 2);
      break;
    case 9:
      context.moveTo(18, -5);
      context.bezierCurveTo(7, 8, -20, 4, -20, -15);
      context.bezierCurveTo(-20, -36, 18, -36, 20, -15);
      context.bezierCurveTo(22, 2, 17, 20, -3, 31);
      break;
    default:
      return;
  }
  context.stroke();
}

/* Different strokes, used only to check the trained model. Testing on the
 * training shapes could reward memorizing them. */
function drawAlternateDigit(context, digit) {
  context.beginPath();
  switch (digit) {
    case 0:
      context.ellipse(140, 140, 62, 96, 0, 0, Math.PI * 2);
      break;
    case 1:
      context.moveTo(115, 70);
      context.lineTo(142, 46);
      context.lineTo(142, 232);
      break;
    case 2:
      context.moveTo(76, 88);
      context.bezierCurveTo(104, 35, 205, 47, 202, 98);
      context.bezierCurveTo(200, 128, 145, 163, 77, 224);
      context.lineTo(210, 224);
      break;
    case 3:
      context.moveTo(82, 68);
      context.bezierCurveTo(185, 30, 215, 88, 144, 132);
      context.bezierCurveTo(225, 132, 211, 238, 77, 216);
      break;
    case 4:
      context.moveTo(192, 235);
      context.lineTo(192, 45);
      context.moveTo(190, 55);
      context.lineTo(72, 174);
      context.lineTo(225, 174);
      break;
    case 5:
      context.moveTo(205, 56);
      context.lineTo(85, 56);
      context.lineTo(78, 132);
      context.bezierCurveTo(180, 102, 226, 151, 202, 209);
      context.bezierCurveTo(175, 264, 92, 238, 70, 211);
      break;
    case 6:
      context.moveTo(194, 60);
      context.bezierCurveTo(91, 35, 62, 145, 81, 207);
      context.bezierCurveTo(101, 270, 218, 235, 203, 165);
      context.bezierCurveTo(189, 105, 94, 113, 79, 175);
      break;
    case 7:
      context.moveTo(66, 57);
      context.lineTo(215, 57);
      context.lineTo(112, 235);
      break;
    case 8:
      context.ellipse(140, 93, 50, 46, 0, 0, Math.PI * 2);
      context.moveTo(204, 181);
      context.ellipse(140, 181, 63, 55, 0, 0, Math.PI * 2);
      break;
    case 9:
      context.moveTo(202, 147);
      context.bezierCurveTo(170, 180, 76, 154, 78, 92);
      context.bezierCurveTo(80, 29, 198, 32, 204, 96);
      context.bezierCurveTo(210, 158, 181, 211, 104, 235);
      break;
    default:
      return;
  }
  context.stroke();
}

function renderSyntheticDigit(canvas, label, random, useVector) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const size = Math.min(canvas.width, canvas.height);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.save();
  context.translate(
    canvas.width / 2 + (random.next() - 0.5) * size * 0.05,
    canvas.height / 2 + (random.next() - 0.5) * size * 0.04,
  );
  context.rotate((random.next() - 0.5) * 0.2);
  context.scale(0.9 + random.next() * 0.2, 0.9 + random.next() * 0.18);

  if (useVector) {
    const unit = size / 80;
    context.scale(unit, unit);
    context.strokeStyle = "#ffffff";
    context.lineWidth = 5.5 + random.next() * 2.2;
    context.lineCap = "round";
    context.lineJoin = "round";
    drawVectorDigit(context, label);
  } else {
    const fonts = ["Arial", "Verdana", "Georgia", "Times New Roman"];
    const font = fonts[Math.floor(random.next() * fonts.length)];
    const weight = random.next() < 0.45 ? "600" : "400";
    context.fillStyle = "#ffffff";
    context.font = `${weight} ${size * (0.68 + random.next() * 0.08)}px ${font}`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(String(label), 0, size * 0.015);
  }
  context.restore();
}

/* Checks alternate between the unseen strokes above and new random variations
 * of the fonts that training also uses. */
function renderDrawingCheckDigit(canvas, label, random, useAlternatePath) {
  if (!useAlternatePath) {
    renderSyntheticDigit(canvas, label, random, false);
    return;
  }

  const context = canvas.getContext("2d", { willReadFrequently: true });
  const size = Math.min(canvas.width, canvas.height);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.save();
  context.translate(
    canvas.width / 2 + (random.next() - 0.5) * size * 0.04,
    canvas.height / 2 + (random.next() - 0.5) * size * 0.035,
  );
  context.rotate((random.next() - 0.5) * 0.15);
  context.scale(0.92 + random.next() * 0.16, 0.92 + random.next() * 0.15);
  context.scale(size / 280, size / 280);
  context.translate(-140, -140);
  context.strokeStyle = "#ffffff";
  context.lineWidth = 18 + random.next() * 5;
  context.lineCap = "round";
  context.lineJoin = "round";
  drawAlternateDigit(context, label);
  context.restore();
}

function createSyntheticSamples(samplesPerDigit, seed) {
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 96;
  const random = new SeededRandom(seed);
  const samples = [];

  for (let label = 0; label < 10; label += 1) {
    for (let index = 0; index < samplesPerDigit; index += 1) {
      renderSyntheticDigit(canvas, label, random, index % 2 === 0);
      const pixels = canvasToPixels(canvas);
      if (!pixels) {
        throw new Error(`Could not rasterize synthetic digit ${label}`);
      }
      samples.push({ label, pixels });
    }
  }
  return samples;
}

function createDrawingCheckSamples(samplesPerDigit, seed) {
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 96;
  const random = new SeededRandom(seed);
  const samples = [];

  for (let label = 0; label < 10; label += 1) {
    for (let index = 0; index < samplesPerDigit; index += 1) {
      renderDrawingCheckDigit(canvas, label, random, index % 2 === 0);
      const pixels = canvasToPixels(canvas);
      if (!pixels) {
        throw new Error(`Could not rasterize drawing check ${label}`);
      }
      samples.push({ label, pixels });
    }
  }
  return samples;
}
