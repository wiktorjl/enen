# enen — learning neural networks in C
[Follow one training example](#follow-one-training-example) ·
[Compress an image in the terminal](#compress-an-image-in-the-terminal) ·
[Compress without losing a pixel](#compress-without-losing-a-pixel) ·
[Compress an image in the browser](#compress-an-image-in-the-browser) ·
[Run the browser demo](https://soto.wiktor.io/enen/)

An educational implementation of a fully connected neural network in plain C.
The aim is to make the path from inputs to predictions—and from a loss back to
weight updates—small enough to read, trace, and experiment with. The network
math lives in [src/nn.c](src/nn.c), with no machine-learning framework behind it.

The digit classifier learns to map images to labels. The image compression
demo learns to map pixel coordinates to brightness. Both use the same C
implementation that powers the WebAssembly digit demo. A
[lossless image codec](#compress-without-losing-a-pixel) tests how much a tiny
network can add to conventional prediction.

## See learning and inference

**Training:** the browser updates the C model and displays snapshots of its
actual training examples, activations, and weights.

![Training the C neural network in the browser, with epoch progress and live layer activations](docs/screenshots/training.png)

**Inference:** a freehand seven drawn with pointer strokes is recognized by the
trained C model. The interface shows class probabilities alongside the network's
response.

![The trained C neural network recognizing a freehand seven, with its predicted class, probabilities, and network activations](docs/screenshots/inference.png)

The prediction card averages C predictions over nearby input variations. The
network monitor shows a direct forward pass of the centered input, so the two
views illustrate different parts of the inference pipeline.
These screenshots show the configurable `64 → 48 → 24 → 10` experiment.

**Image compression:** the **Image** mode fits a small network to one grayscale
picture, so that the saved weights are the compressed file. Here a
`14 → 16 → 12 → 1` network stores a 1,024-byte picture in 513 bytes, shown as
original, trained network, and saved file.

![The image compression page: a 32 by 32 cat shown as original, as decoded by the trained network, and as decoded from the 513-byte saved file, with the error curve below](docs/screenshots/image-compression.png)

The error curve starts high and ends in a long tail. It also marks the error of
the saved file: with 4-bit weights, rounding pushes it far above the trained
network's.

![Error against epoch on a log scale, with the 4-bit saved file marked well above the end of the curve](docs/screenshots/image-error-curve.png)

## Follow one training example

Start with [`Net` in nn.h](src/nn.h). It holds the layer sizes, weights,
biases, activations, and deltas. Then follow these two calls from
[training.c](src/training.c) into [nn.c](src/nn.c).

```c
forward_pass(inputs[sample], net);
backward_pass(targets[sample], net, learning_rate);
```

Hidden neurons compute `a = sigmoid(b + sum(input * weight))`. For classification,
softmax converts logits into a class distribution. For a one-hot target,
cross-entropy is `-log(p_true)` and its logit derivative is `p - target`.
The code stores the negative gradient, `target - p`, so the stochastic
gradient descent (SGD) update uses `+=`.

```text
output_delta = target - probability
hidden_delta = activation * (1 - activation) * sum(weight * next_delta)
weight += learning_rate * source_activation * destination_delta
bias   += learning_rate * destination_delta
```

Try [the gradient check](tests/test_gradients.c) before training on digits.
It nudges each weight and bias up and down, then compares the change in loss
with the derivative from backpropagation. It checks both classification and
scalar regression with two hidden layers and needs no dataset.

```bash
make build/test_gradients
./build/test_gradients
```

### Where to read next

| Question | Source |
|---|---|
| How do weights and biases start? | [model.c](src/model.c) builds the layers with Xavier uniform weights and zero biases. |
| Why compute every delta before changing any weights? | [nn.c](src/nn.c) needs the original weights to propagate the error to earlier layers. |
| How does one update become a training run? | [training.c](src/training.c) shuffles the examples and takes one SGD step per example. |
| How good are the predictions? | [evaluation.c](src/evaluation.c) counts correct predictions, computes mean cross-entropy, and fills a confusion matrix. |
| How do the pieces fit together? | [train_digits.c](src/cli/train_digits.c) trains, evaluates, and saves a network. |

The [mathematical walkthrough](docs/DIGITS.md) follows the same steps.
[src/io](src/io) handles configuration, datasets, and saved models.
[src/web](src/web) connects the C network to the browser demo.

The C core uses sigmoid hidden layers. With two or more outputs it uses
softmax and cross-entropy. One output selects sigmoid and squared error for
targets in `[0, 1]`. The digit configuration files and CSV loader still require
at least two classes.

## Build and run the demonstration

Native requirements: a C11 compiler on a POSIX system such as Linux or macOS,
GNU Make, the standard math library, and zlib 1.2.9 or newer with its headers
(`zlib1g-dev` on Debian and Ubuntu). Only the lossless codec uses zlib.

```bash
make all
make check
./build/digits
```

Executables are written to `build/`. The digit demonstration loads
`conf/digits.conf`, trains on the training split, reports held-out test accuracy,
cross-entropy, and a confusion matrix, then saves `models/digits.model`.
Evaluate a saved model without retraining:

```bash
./build/digits --load models/digits.model
```

### Compress an image in the terminal

```bash
make -s inr-demo
```

[The demo](src/cli/inr.c) generates a 32×32 grayscale heart. Each pixel is a
key-value pair with key `(column / 31, row / 31)` and value `brightness / 255`.
SGD fits the network to these pairs. This is an implicit neural representation
(INR). To decode the image, call `predict` at every coordinate. Try it in a new
process using only the saved model and the decoder's fixed 32×32 grid.

```bash
./build/inr --load models/heart.model
```

At epochs 0, 200, 1,000 and 3,000 the program prints the reconstruction and
the mean squared error (MSE) over all 1,024 pixels. It measures each prediction
before rounding it to one of five terminal shades. For a prediction `p`, the
negative gradient used by [backpropagation](src/nn.c) is
`2 * (target - p) * p * (1 - p)`.

**Count the bytes as well as the values.** The default `2 → 6 → 5 → 1` model
has `(2 + 1) × 6 + (6 + 1) × 5 + (5 + 1) × 1 = 59` weights and biases.
With eight-byte doubles, the [saved model](src/io/model_io.c) takes
`59 × 8 + 28 = 500` bytes including its header. The raw 8-bit image takes
1,024 bytes, giving about 2.05:1 compression. Both sizes exclude decoder code.

Try these runs to compare edge detail and interpolation. You can also pass
options directly to Make with `make -s inr-demo INR_FLAGS="--missing"`.

```bash
./build/inr --positional
./build/inr --missing
./build/inr --positional --missing
```

- `--positional` adds `sin(2πx), cos(2πx), sin(2πy), cos(2πy)` to `x, y`.
  The `6 → 4 → 5 → 1` network keeps the same 59-parameter budget.
- `--missing` marks 307 randomly selected pixels with `··` and trains on the
  remaining 717. The extra held-out MSE measures only those 307 unseen keys.
  Both networks use the same split and shuffle order on a given system.

Each run prints its own model path. The decoder selects the input features
from the saved layer sizes. The demo fixes the random seed, though results
can vary across C libraries.

#### Compress your own image

`compress` and `decompress` work on square grayscale
[PGM](https://netpbm.sourceforge.net/doc/pgm.html) images up to 64×64. Convert
another format first, for example with ImageMagick:

```bash
magick photo.jpg -colorspace Gray -resize 64x64 -background black \
    -gravity center -extent 64x64 photo.pgm
make build/inr
./build/inr compress photo.pgm photo.model --hidden 36,28 --frequencies 5
./build/inr decompress photo.model restored.pgm --size 64
```

`compress` also takes `--bits` (64, 32, or 2 to 16; default 8) and `--epochs`
(default 3000). The default `14 → 16 → 12 → 1` network writes a 513-byte file.
The model does not store the image size, so pass `--size` to `decompress`. Any
size from 2 to 1024 works; a larger one samples the network between the
original pixels and adds no real detail.

### Compress without losing a pixel

`enen_gate` compresses an image to a file that restores it exactly:

```bash
make build/enen_gate
./build/enen_gate draw circle circle.pgm
./build/enen_gate compress circle.pgm circle.enl
./build/enen_gate decompress circle.enl circle-restored.pgm
cmp circle.pgm circle-restored.pgm
```

`draw` saves one of eight built-in test images. Your own images must be square
8-bit grayscale PGM files up to 64×64, which [the command
above](#compress-your-own-image) makes from a photo. Existing files are never
replaced. To run the program from any directory, install it with
`sudo install build/enen_gate /usr/local/bin/`.

Each pixel is predicted from its left and upper neighbors, and the file stores
the difference. The program tries nine ways to do that, from plain zlib to rules
that change from pixel to pixel, and keeps the smallest file. In two of them, a
network with 17 four-bit weights chooses between two prediction rules by looking
at the position of the pixel. Its nine bytes are stored only if they save more
than that. `probe` compresses an image and shows how each way did:

```text
$ ./build/enen_gate probe circle.pgm probed.enl
Mode                    Bytes
0  Raw                   4106
1  zlib                  3521
2  zlib on residuals     2141
3  One rule              1902
4  One threshold         1812
5  Local                 1735
6  Local + threshold     1742
7  Network               1827   (at best 1614)
8  Hybrid                1733   (at best 1682)
Saved probed.enl: 1733 bytes, mode 8 (Hybrid)
Compression ratio: 4096 raw bytes / 1733 file bytes = 2.36:1
```

On 64×64 tiles of photographs, the files are 22% smaller than with gzip and 5.5%
smaller than with PNG. The network has almost no part in that. The circle is the
only built-in image where it wins, and that image was made to suit it.
`./build/enen_gate bench` compares all eight.

[Lossless compression, step by step](docs/LOSSLESS_TUTORIAL.md) explains the
method from a single pixel to the finished file. [How the lossless codec
works](docs/LOSSLESS.md) is the reference for the file format, the search, and the
results.

### Compress an image in the browser

Serve the page as described under [Browser laboratory](#browser-laboratory),
then open <http://localhost:8080/inr.html>, or follow **Image** in the header.
[inr_image.c](src/inr_image.c) holds the heart, the input encoding and the
training step for both front ends, and [inr_api.c](src/web/inr_api.c) compiles
it into a separate `inr.wasm`.

The page animates training, plots the error against the epoch as it falls,
records the four checkpoints, and shows the saved file as a hex dump. **Use
random shape** swaps the heart for a busier built-in picture (a spiral, gear,
cat, snowflake, sunburst and others) that 59 parameters cannot reproduce. You
can also choose, paste or drop your own picture. The browser scales it to fit
32×32 or 64×64 grayscale on black, and the image never leaves the page. **View
nn.c** opens the same source viewer as the digits page. Emscripten's `rand`
differs from glibc's, so browser weights and held-out pixels differ from the
terminal run.

The page also lets you change the network and how its file is stored:
encoding frequencies, the two hidden layer widths, epochs, and the precision
of the saved weights. Training always uses doubles; precision applies only when
the file is written, and after training the page shows the network loaded back
from that file. Presets compare networks of about 500 bytes. On the heart, 59
parameters stored as doubles reach an MSE near 0.002, while 457 parameters
stored as 8-bit integers (513 bytes) get below 0.0001. Storing 881
parameters at 4 bits fits the same budget but rounds away most of what they
learned: the error curve marks the saved file's error beside the trained
network's, so the jump shows. The byte budget turns red when the file grows
past the size of the image, because it is then no longer compression.

### Saved model precision

`save_net()` writes exact 64-bit doubles (format version 1), which is what the
digit recognizer uses. [`save_net_bits()`](src/io/model_io.c) can write the
same network with less precision (format version 2): 32-bit floats, or signed
integers of 2 to 16 bits with one float scale per weight matrix and bias
vector, packed without gaps. `load_net()` reads either version back into a
double-precision network, and `model_file_bytes()` predicts a file's exact size.

### Browser laboratory

Serve the included browser artifacts over HTTP:

```bash
python3 -m http.server 8080 --directory webapp
```

Open <http://localhost:8080>. Use **Train** to choose a network shape, learning
rate, and epoch count, then watch the network learn. **Pause animation** freezes
visual updates while C training continues. **Finish without animation** finishes
all selected epochs with larger calls into C. When training finishes, use
**Recognize** to draw, erase, and inspect predictions. The browser saves the
model only if it meets all three accuracy targets. **View nn.c** opens the C
code for forward propagation and backpropagation.

[Emscripten](https://emscripten.org/) is required to rebuild the browser assets:

```bash
make web
```

Rebuild after changing the C core, dataset loader, persistence helper, or browser
facade. `webapp/enen.js` and `webapp/enen.wasm` are generated from those sources;
JavaScript handles the interface and drawing normalization. Forward propagation,
backpropagation, and learned parameters stay in C. See
[webapp/README.md](webapp/README.md) for the browser workflow in detail.

Use HTTP rather than opening `index.html` directly: a `file://` tab cannot fetch
the Wasm module or datasets. Validated models are kept in IndexedDB, local to
the browser profile and site origin, and checked again when restored.

## The digit-recognition use case

Each example is an 8×8 grayscale image with one of ten labels, 0–9. The default
experiment has 17,226 trainable parameters:

```text
64 inputs → 128 sigmoid units → 64 sigmoid units → 10-way softmax
```

The repository includes the official UCI optical-digits split in two forms:

- `datasets/optdigits.tra` and `datasets/optdigits.tes`: 3,823 training and
  1,797 test rows, with integer pixel intensities from 0 through 16.
- `datasets/UCI_digits_train.csv` and `datasets/UCI_digits_test.csv`: the same
  rows with each pixel divided by 16. Every normalized row contains 64 features
  in `[0, 1]`, followed by its integer class label, with no header.

The [dataset loader](src/io/dataset.c) validates every field and produces
one-hot targets. Use [the converter](src/cli/convert_optdigits.c) to regenerate
the normalized CSVs.

```bash
./build/convert_optdigits \
  datasets/optdigits.tra datasets/UCI_digits_train.csv \
  datasets/optdigits.tes datasets/UCI_digits_test.csv
```

Conversion rejects input/output aliases, including symbolic and hard links.
Both CSV conversion and model saving use temporary files and atomic replacement
so that a failed write preserves the previous output.

The browser additionally trains on 800 generated drawing variations and checks
160 separate drawing variations after training. Both sets use the same centering
and normalization as the live drawing canvas. The original UCI test split
remains outside training.

### Change the experiment

The three classifier programs read `conf/digits.conf`.

```ini
input_size=64
hidden_layers=128,64
output_size=10
learning_rate=0.05
epochs=25
train_dataset=datasets/UCI_digits_train.csv
test_dataset=datasets/UCI_digits_test.csv
```

Each field is required exactly once. Hidden widths, learning rate, and epochs
are useful starting points for experiments; keep dataset dimensions consistent
with the network. Saved models must match the configured input and output sizes.

[`accuracy`](src/cli/measure_accuracy.c) repeats independently initialized
training runs and summarizes their held-out accuracies.
[`gym`](src/cli/tune_hyperparameters.c) compares learning rates and epoch
counts, reserving every fifth training row for validation. Candidates share
an initialization and shuffle seed so their settings can be compared fairly.

```bash
./build/accuracy 10
./build/accuracy --load models/digits.model
./build/gym
```

Tuning from a saved model requires a separate normalized validation CSV:

```bash
./build/gym --load models/digits.model --validation path/to/unseen_validation.csv
```

Those examples must have been withheld from **all prior training** of the model.
With explicit validation, candidates fit the full configured training dataset;
`gym` rejects validation examples that overlap configured training or test data,
including copied rows. The model format does not record training history, so
the caller must also ensure independence from any earlier imported data.

## Verification

```bash
make check
make web-check
make browser-check
```

- `check` verifies data loading, numerical gradients, learning, image compression
  and interpolation, lossless round trips, detection of damaged files, model round
  trips, failed-save recovery, converter safety, validation isolation, and exact
  CSV regeneration. It also runs the native browser-API accuracy gate.
- `web-check` rebuilds and exercises the generated Wasm, checks JavaScript
  syntax, and verifies that the browser's source and dataset copies match the
  canonical files. It requires Emscripten and Node.js.
- `browser-check` exercises startup, training, inference, local model storage,
  recovery, and responsive layouts in Chrome or Chromium. It requires Node.js;
  set `BROWSER` to the browser executable if it is not on `PATH`.

## Deploy the browser demo

The Docker image rebuilds the C/Wasm artifacts and serves static files with
unprivileged Nginx on port 8080. The supplied Compose stack uses the existing
external `proxy` network and publishes no host port:

```bash
docker network inspect proxy
docker compose up -d --build
docker compose ps
```

The supplied Traefik labels serve <https://soto.wiktor.io/enen/> using the
`websecure` entrypoint and `letsencrypt` resolver. They redirect `/enen` to
`/enen/` before stripping the prefix, preserving relative asset URLs. HTTP-to-HTTPS
redirection is assumed to be configured in Traefik. Models remain in visitors'
browser storage, so no server model volume is required.

To deploy from a registry, replace `image: enen:latest` in `compose.yaml` and
omit the `build` block on the server.
