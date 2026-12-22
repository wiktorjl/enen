import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const loaderSource = fs.readFileSync("webapp/inr.js", "utf8");
const createInrModule = vm.runInThisContext(
  `${loaderSource}\ncreateInrModule;`,
  { filename: "webapp/inr.js" },
);

const wasm = await createInrModule({
  wasmBinary: fs.readFileSync("webapp/inr.wasm"),
  printErr: (message) => console.error(`[C/Wasm] ${message}`),
});

const LIVE = 0;
const STORED = 1;
const side = wasm._inr_web_side();
const pixels = side * side;
assert.equal(pixels, 1024);
assert.equal(wasm._inr_web_max_frequencies(), 5);
assert.equal(wasm._inr_web_max_hidden(), 48);
assert.equal(wasm._inr_web_max_side(), 64);

const save = (path, bits) => wasm.ccall("inr_web_save", "number", ["string", "number"], [path, bits]);
const heldOutSet = () =>
  Array.from({ length: pixels }, (_, index) => wasm._inr_web_is_held_out(index));
const heldOutCount = (count) =>
  Array.from({ length: count }, (_, index) => wasm._inr_web_is_held_out(index)).filter(Boolean).length;

function trainAll() {
  const started = performance.now();
  const total = wasm._inr_web_total_epochs();
  while (wasm._inr_web_epoch() < total) {
    assert.ok(wasm._inr_web_train(100) > 0, "training advances");
  }
  assert.equal(wasm._inr_web_train(100), total, "training stops at the final epoch");
  return (performance.now() - started) / 1000;
}

// The terminal demo's two 59-parameter shapes, with and without missing pixels.
const results = [];
const heldOut = {};
for (const [frequencies, hidden1] of [[0, 6], [1, 4]]) {
  for (const missing of [0, 1]) {
    const name = `${frequencies ? "positional" : "raw"}${missing ? "-missing" : ""}`;
    assert.equal(wasm._inr_web_start(32, frequencies, hidden1, 5, missing, 3000), 0, `${name} starts`);
    assert.equal(wasm._inr_web_parameters(), 59, `${name} keeps the 59-parameter budget`);
    assert.equal(wasm._inr_web_layer_size(0), frequencies ? 6 : 2);
    assert.equal(wasm._inr_web_training_samples(), missing ? 717 : 1024);
    heldOut[name] = heldOutSet();
    assert.equal(heldOut[name].filter(Boolean).length, missing ? 307 : 0);
    const initial = wasm._inr_web_mse(LIVE, 0);
    const seconds = trainAll();

    const mse = wasm._inr_web_mse(LIVE, 0);
    assert.ok(mse < 0.01 && mse < initial / 10, `${name} reconstructs the heart: ${mse}`);
    if (missing) {
      assert.ok(wasm._inr_web_mse(LIVE, 1) < 0.015, `${name} interpolates held-out pixels`);
    } else {
      assert.ok(Number.isNaN(wasm._inr_web_mse(LIVE, 1)));
    }

    // 64-bit files are exact: the loaded network decodes identical pixels.
    assert.equal(wasm._inr_web_has_file(), 0);
    assert.equal(save(`/${name}.model`, 64), 0);
    assert.equal(wasm.FS.readFile(`/${name}.model`).length, 500, "64-bit file is 500 bytes");
    assert.equal(wasm._inr_web_file_bytes(64), 500);
    assert.equal(wasm._inr_web_file_difference(), 0, "64-bit file decodes exactly");
    assert.equal(wasm._inr_web_mse(STORED, 0), mse);
    const centre = wasm._inr_web_predict(STORED, 0.5, 0.5);
    assert.ok(centre > 0 && centre < 1, "continuous coordinates decode between pixels");
    results.push(`${name} ${mse.toFixed(6)} in ${seconds.toFixed(2)}s`);
  }
}
assert.deepEqual(heldOut["raw-missing"], heldOut["positional-missing"], "both shapes share one split");

// Every precision writes exactly the predicted size; fewer bits cost more error.
const precisionErrors = {};
for (const bits of [64, 32, 16, 12, 8, 6, 4, 3, 2]) {
  const path = `/heart-${bits}.model`;
  assert.equal(save(path, bits), 0, `${bits}-bit save`);
  assert.equal(wasm.FS.readFile(path).length, wasm._inr_web_file_bytes(bits), `${bits}-bit size`);
  precisionErrors[bits] = wasm._inr_web_mse(STORED, 0);
}
assert.equal(wasm._inr_web_file_bytes(8), 32 + 6 * 4 + 59, "8-bit: header, six scales, 59 bytes");
assert.ok(precisionErrors[8] < precisionErrors[64] * 1.5, "8 bits barely changes the image");
assert.ok(precisionErrors[2] > precisionErrors[8], "2 bits loses detail");
assert.equal(save("/bad.model", 1), -1, "unsupported precision is refused");
assert.equal(wasm._inr_web_has_file(), 0, "a failed save leaves no decoded file");
assert.equal(save("/again.model", 8), 0);
wasm._inr_web_train(1);
assert.equal(wasm._inr_web_has_file(), 0, "training again discards the decoded file");

// Same bytes, more parameters: 457 parameters at 8 bits is a 513-byte file.
assert.equal(wasm._inr_web_start(32, 3, 16, 12, 0, 1000), 0);
assert.equal(wasm._inr_web_parameters(), 457);
assert.equal(wasm._inr_web_layer_size(0), 14);
assert.equal(wasm._inr_web_file_bytes(8), 513);
const largeSeconds = trainAll();
assert.equal(save("/large.model", 8), 0);
const largeMse = wasm._inr_web_mse(STORED, 0);
assert.ok(largeMse < precisionErrors[64], `457 parameters at 8 bits beats 59 at 64: ${largeMse}`);

for (const [frequencies, hidden1, hidden2, epochs] of [
  [6, 4, 4, 100], [-1, 4, 4, 100], [1, 0, 4, 100], [1, 4, 49, 100], [1, 4, 4, 0], [1, 4, 4, 20001],
]) {
  assert.equal(wasm._inr_web_start(32, frequencies, hidden1, hidden2, 0, epochs), -1, "invalid knobs are refused");
  assert.equal(wasm._inr_web_parameters(), 0);
}

// 64x64: four times the pixels, the same heart, and its own held-out split.
for (const size of [0, 16, 48, 128]) {
  assert.equal(wasm._inr_web_start(size, 1, 4, 5, 0, 100), -1, `size ${size} is refused`);
}
assert.equal(wasm._inr_web_start(64, 2, 11, 10, 1, 1000), 0);
assert.equal(wasm._inr_web_side(), 64);
assert.equal(wasm._inr_web_parameters(), 252);
assert.equal(wasm._inr_web_training_samples(), 4096 - 1229, "30% of 4,096 pixels are held out");
assert.equal(heldOutCount(4096), 1229);
const big = Array.from({ length: 4096 }, (_, index) => wasm._inr_web_target(index));
assert.ok(big.every((value, index) => value === big[Math.floor(index / 64) * 64 + 63 - (index % 64)]),
  "the 64x64 heart is mirror symmetric");
assert.ok(big[32 * 64 + 32] > 0.5 && big[0] === 0, "the 64x64 heart is filled and its corners empty");
assert.ok(Number.isNaN(wasm._inr_web_target(4096)));
const bigSeconds = trainAll();
assert.equal(save("/big.model", 64), 0);
assert.equal(wasm.FS.readFile("/big.model").length, 28 + 252 * 8, "the file size does not depend on the image size");
const bigMse = wasm._inr_web_mse(STORED, 0);
assert.ok(bigMse < 0.002 && wasm._inr_web_mse(STORED, 1) < 0.004, `64x64 heart reconstructs: ${bigMse}`);

// A custom image replaces the heart for later runs, rounded to 8-bit gray.
assert.equal(wasm._inr_web_start(32, 0, 6, 5, 0, 3000), 0);
const heart = Array.from({ length: pixels }, (_, index) => wasm._inr_web_target(index));
assert.equal(wasm._inr_web_set_custom_pixel(-1, 0.5), -1);
assert.equal(wasm._inr_web_set_custom_pixel(4096, 0.5), -1, "custom pixels stop at 64x64");
assert.equal(wasm._inr_web_set_custom_pixel(0, 1.5), -1);
assert.equal(wasm._inr_web_set_custom_pixel(0, Number.NaN), -1);
const ring = Array.from({ length: pixels }, (_, index) => {
  const radius = Math.hypot((index % side) - 15.5, Math.floor(index / side) - 15.5);
  return Math.abs(radius - 9) < 3 ? 0.9 : 0.1;
});
ring.forEach((value, index) => assert.equal(wasm._inr_web_set_custom_pixel(index, value), 0));
wasm._inr_web_use_custom_image(1);
assert.equal(wasm._inr_web_start(32, 1, 4, 5, 0, 3000), 0);
ring.forEach((value, index) =>
  assert.equal(wasm._inr_web_target(index), Math.round(255 * value) / 255),
);
const ringStart = wasm._inr_web_mse(LIVE, 0);
trainAll();
const ringMse = wasm._inr_web_mse(LIVE, 0);
assert.ok(ringMse < ringStart / 4, `custom image trains: ${ringStart} -> ${ringMse}`);
wasm._inr_web_use_custom_image(0);
assert.equal(wasm._inr_web_start(32, 0, 6, 5, 0, 3000), 0);
assert.deepEqual(
  Array.from({ length: pixels }, (_, index) => wasm._inr_web_target(index)),
  heart,
  "switching back restores the heart",
);

wasm._inr_web_cleanup();
assert.ok(Number.isNaN(wasm._inr_web_predict(LIVE, 0.5, 0.5)));
assert.ok(Number.isNaN(wasm._inr_web_predict(STORED, 0.5, 0.5)));

console.log(
  `INR Wasm: ${results.join("; ")}; heart MSE by bits ` +
    Object.entries(precisionErrors)
      .sort((left, right) => right[0] - left[0])
      .map(([bits, mse]) => `${bits}:${mse.toFixed(5)}`)
      .join(" ") +
    `; 457 params at 8 bits ${largeMse.toFixed(6)} in ${largeSeconds.toFixed(2)}s; 64x64 heart ${bigMse.toFixed(6)} in ${bigSeconds.toFixed(1)}s; custom ring ${ringMse.toFixed(6)}`,
);
