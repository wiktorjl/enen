# Tutorial: Compress an Image into a Neural Network

In this tutorial you will store a picture as the weights of a small neural
network, save those weights to a file half the size of the picture, and get the
picture back. Each step explains one idea, shows the C code that implements it,
and gives you something to run.

| Step | Idea | Code |
|---|---|---|
| [1](#step-1-treat-the-image-as-a-function) | An image is a function | [inr_image.c](../src/inr_image.c) |
| [2](#step-2-count-the-budget) | The weights are the file, so count them | [inr_image.c](../src/inr_image.c) |
| [3](#step-3-predict-one-pixel) | Forward pass | [nn.c](../src/nn.c) |
| [4](#step-4-learn-from-one-pixel) | Loss and backpropagation | [nn.c](../src/nn.c) |
| [5](#step-5-train-on-the-whole-picture) | Stochastic gradient descent | [inr_image.c](../src/inr_image.c) |
| [6](#step-6-help-the-network-see-detail) | Positional encoding | [inr_image.c](../src/inr_image.c) |
| [7](#step-7-write-the-file) | Quantization and bit packing | [model_io.c](../src/io/model_io.c) |
| [8](#step-8-decompress-at-any-size) | Decoding and interpolation | [inr_image.c](../src/inr_image.c) |
| [9](#step-9-follow-the-browser-app) | The same C code in the browser | [inr_api.c](../src/web/inr_api.c), [inr_app.js](../webapp/js/inr_app.js) |

You should be able to read C and know what a derivative is. You do not need to
have used neural networks before.

## Set up

You need a C11 compiler, GNU Make, and a POSIX system such as Linux or macOS.
Run every command from the repository root.

```bash
make build/inr
./build/inr
```

This trains a network on a 32×32 heart and prints what the network has learned
at epochs 0, 200, 1,000 and 3,000. The first reconstruction is a flat gray square.
The last is clearly a heart. The rest of the tutorial explains what happened in
between.

The numbers below come from a Linux machine with glibc. The programs fix the
random seed, but C libraries generate different random sequences, so expect
your numbers to differ slightly on other systems.

## Step 1: Treat the image as a function

**Theory.** A grayscale image is usually an array: position 0 holds a
brightness, position 1 holds the next, and so on. You can also see it as a
function that takes a position and returns a brightness.

```text
f(x, y) = brightness
```

If you can find a compact formula that gives nearly the right brightness at
every pixel, you can store the formula instead of the pixels. This is called an
*implicit neural representation* (INR) when the formula is a neural network.

This use of a network is unusual. A classifier trains on many images and must
work on new ones. Here the network trains on a single image, and its only job
is to memorize that image.

**Code.** Both coordinates are scaled to run from 0 to 1.

```c
static double pixel_coordinate(int index, int side) {
    return (double)index / (side - 1);
}
```

Brightness is scaled the same way, so 0 is black and 1 is white. For a 32×32
image this gives 1,024 training examples, one per pixel:

```text
input   (column / 31, row / 31)
target  brightness / 255
```

The built-in heart is itself computed by a function, `inr_heart()`, so the demo
needs no image file. For your own pictures, [pgm.c](../src/io/pgm.c) reads PGM,
a format that is little more than a short text header followed by one byte per
pixel.

## Step 2: Count the budget

**Theory.** The network's weights and biases are what you will save, so they
are the compressed file. The network must therefore be small. With unlimited
weights it could memorize any picture, but the file would be larger than the
original.

In a fully connected network, every neuron has one weight for each neuron in
the previous layer, plus one bias. The demo's network has 2 inputs, hidden
layers of 6 and 5 neurons, and 1 output:

```text
(2 + 1) × 6 + (6 + 1) × 5 + (5 + 1) × 1 = 59 parameters
```

**Code.** `inr_parameter_count()` does the same sum.

```c
    for (int layer = 1; layer < net->num_layers; layer++) {
        /* Each neuron has one weight per input and one bias. */
        parameters += (net->layer_sizes[layer - 1] + 1) * net->layer_sizes[layer];
    }
```

Stored as 8-byte doubles with a 28-byte header, 59 parameters take
`59 × 8 + 28 = 500` bytes. The raw image takes 1,024 bytes, one per pixel. That
is a compression ratio of 2.05:1.

The parameters live in the `Net` struct in [nn.h](../src/nn.h). `weights[layer]`
and `biases[layer]` lead from one layer to the next. `activations` and `deltas`
are working memory for the next two steps and are never saved.

## Step 3: Predict one pixel

**Theory.** To predict a brightness, the network passes the coordinates through
its layers. Each neuron adds up its weighted inputs and its bias, then squeezes
the result into the range 0 to 1 with the sigmoid function.

```text
z_j = b_j + sum_i(a_i * w_ij)
a_j = sigmoid(z_j) = 1 / (1 + exp(-z_j))
```

The sigmoid matters because it is curved. Without it, any stack of layers would
collapse into a single linear function, and the network could only draw a flat
gradient. On the output neuron it has a second benefit: the prediction is
always a valid brightness.

You can picture a first-layer neuron as a soft edge across the image. Its two
weights set the edge's direction and sharpness, and its bias sets the position.
Later layers combine these edges into shapes.

**Code.** This is the core of `forward_pass()`:

```c
        for (size_t destination = 0; destination < destination_count; destination++) {
            double weighted_sum = net->biases[layer][destination];
            for (size_t source = 0; source < source_count; source++) {
                size_t weight_index = source * destination_count + destination;
                weighted_sum += source_activations[source] * weights[weight_index];
            }
            destination_activations[destination] = layer + 1 == output_layer
                ? weighted_sum
                : sigmoid(weighted_sum);
        }
```

The output layer is handled after the loop. With one output, as here, it also
gets a sigmoid. With several outputs, as in the digit classifier, it gets a
softmax instead.

**Try it.** Save this program as `build/one_pixel.c`. It pushes one pixel
through an untrained network, takes one learning step, and tries again. It also
saves two test pictures for later steps.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "inr_image.h"
#include "io/pgm.h"
#include "model.h"

static void print_layer(const char *name, const double *values, int count) {
    printf("%-9s", name);
    for (int i = 0; i < count; i++) {
        printf(" %+.4f", values[i]);
    }
    putchar('\n');
}

int main(void) {
    /* Two pictures for later steps: the demo's heart, and rings with much
     * more detail. */
    double heart[INR_PIXELS];
    double rings[INR_PIXELS];
    for (int i = 0; i < INR_PIXELS; i++) {
        int column = i % INR_SIDE, row = i / INR_SIDE;
        heart[i] = inr_heart(column, row, INR_SIDE);
        rings[i] = 0.5 + 0.5 * cos(1.2 * hypot(column - 15.5, row - 15.5));
    }
    if (save_pgm("build/heart.pgm", heart, INR_SIDE, INR_SIDE) != 0 ||
        save_pgm("build/rings.pgm", rings, INR_SIDE, INR_SIDE) != 0) {
        return EXIT_FAILURE;
    }

    Config config = {
        .input_size = 2,
        .num_hidden_layers = 2,
        .hidden_layer_sizes = (int[]){6, 5},
        .output_size = 1,
    };
    srand(42);
    Net *net = create_net(&config);
    if (!net) {
        return EXIT_FAILURE;
    }

    /* The position and brightness of one pixel. */
    int column = 8, row = 10;
    double x = column / 31.0, y = row / 31.0;
    double target = heart[row * INR_SIDE + column];

    double before = inr_predict(net, x, y);
    print_layer("input", net->activations[0], 2);
    print_layer("hidden 1", net->activations[1], 6);
    print_layer("hidden 2", net->activations[2], 5);
    printf("target %.4f   prediction %.4f   squared error %.4f\n",
           target, before, (target - before) * (target - before));

    double weight = net->weights[2][0];
    backward_pass(&target, net, 0.5);
    print_layer("delta 3", net->deltas[3], 1);
    print_layer("delta 2", net->deltas[2], 5);
    print_layer("delta 1", net->deltas[1], 6);
    printf("weights[2][0]: %+.4f -> %+.4f\n", weight, net->weights[2][0]);

    double after = inr_predict(net, x, y);
    printf("prediction after one step %.4f   squared error %.4f\n",
           after, (target - after) * (target - after));
    free_net(net);
    return EXIT_SUCCESS;
}
```

Compile it with the project's own sources and run it:

```bash
cc -std=c11 -Isrc build/one_pixel.c src/inr_image.c src/nn.c src/model.c \
    src/training.c src/io/pgm.c src/io/atomic_file.c -lm -o build/one_pixel
./build/one_pixel
```

The first half of the output is the forward pass:

```text
input     +0.2581 +0.3226
hidden 1  +0.4670 +0.5317 +0.4936 +0.4255 +0.4485 +0.5091
hidden 2  +0.6291 +0.6618 +0.4688 +0.6262 +0.3922
target 0.8314   prediction 0.4022   squared error 0.1842
```

The pixel is bright, at 0.83, but the network says 0.40. Its weights are still
random, so this is a guess. `create_net()` in [model.c](../src/model.c) picks
them at random because identical weights would give every neuron in a layer the
same update, and they would never learn different things.

## Step 4: Learn from one pixel

**Theory.** To improve the guess, first measure how wrong it is. This network
uses the squared error between the target `t` and the prediction `p`:

```text
loss = (t - p)²
```

Then ask of every weight: if I nudge it up, does the loss go up or down, and
how fast? That slope is the gradient. Moving each weight a small distance
against its gradient reduces the loss.

Backpropagation finds all the slopes in one sweep from the output back to the
input. For each neuron it computes a *delta*, which says how the loss responds
to that neuron's weighted sum `z`. By the chain rule, the output's delta is:

```text
dloss/dz = dloss/dp × dp/dz
         = -2 × (t - p) × p × (1 - p)

delta    = -dloss/dz = 2 × (t - p) × p × (1 - p)
```

The factor `p × (1 - p)` is the slope of the sigmoid. The code stores the
*negative* gradient, so a positive delta means "this sum should be larger".

A hidden neuron affects the loss only through the neurons it feeds. It collects
their deltas, weighted by the connections between them:

```text
delta_i = a_i × (1 - a_i) × sum_j(w_ij × delta_j)
```

Finally, a weight's share of the correction depends on the signal that came
through it:

```text
w_ij += learning_rate × a_i × delta_j
b_j  += learning_rate × delta_j
```

**Code.** `backward_pass()` follows these three stages. The output delta:

```c
        double prediction = net->activations[output_layer][0];
        net->deltas[output_layer][0] =
            2.0 * (target[0] - prediction) * sigmoid_derivative(prediction);
```

The hidden deltas, working backward:

```c
            for (size_t destination = 0; destination < destination_count; destination++) {
                size_t weight_index = source * destination_count + destination;
                error += next_deltas[destination] * weights[weight_index];
            }
            net->deltas[layer][source] =
                error * sigmoid_derivative(net->activations[layer][source]);
```

And the update, once every delta is ready:

```c
                weights[weight_index] += learning_rate * next_deltas[destination] *
                                         source_activations[source];
```

The order matters. Changing a weight before its layer has passed the error back
would give the earlier layers gradients for a network that no longer exists.

**Try it.** The second half of the program's output is this backward pass:

```text
delta 3   +0.2064
delta 2   -0.0209 -0.0248 -0.0016 -0.0107 +0.0484
delta 1   -0.0035 -0.0080 +0.0040 +0.0030 -0.0108 -0.0118
weights[2][0]: -0.4349 -> -0.3699
prediction after one step 0.4732   squared error 0.1283
```

You can check it by hand using the values from step 3:

```text
output delta  2 × (0.8314 - 0.4022) × 0.4022 × (1 - 0.4022) = 0.2064
hidden delta  0.6291 × (1 - 0.6291) × (-0.4349 × 0.2064)    = -0.0209
new weight    -0.4349 + 0.5 × 0.6291 × 0.2064               = -0.3700
```

The last line differs from the program in the fourth decimal only because the
inputs here are rounded. One step moved the prediction from 0.40 to 0.47,
toward the target of 0.83.

To check every gradient at once, run the project's gradient test. It nudges
each parameter up and down, measures the change in the loss, and compares that
with what backpropagation computed.

```bash
make build/test_gradients
./build/test_gradients
```

## Step 5: Train on the whole picture

**Theory.** One step makes one pixel better and may make others worse. Training
repeats the step for every pixel, many times. One pass over all the pixels is
an *epoch*. Updating after every single example is called *stochastic gradient
descent* (SGD).

Two details make this work well:

- **Shuffle the pixels.** In row order, the network would see a long run of
  black background, drift toward "everything is black", and then have to
  recover. Random order keeps consecutive updates balanced.
- **Shrink the steps.** Large steps early on find the rough shape quickly. Small
  steps later let the network settle instead of bouncing around the answer.

**Code.** `inr_train_epoch()` is one epoch. It reuses the forward and backward
passes you just followed.

```c
    shuffle_training_order(order, samples);
    for (int j = 0; j < samples; j++) {
        int i = order[j];
        /* Forward pass: backward_pass() uses the activations this leaves in net. */
        inr_predict(net, pixel_coordinate(i % side, side), pixel_coordinate(i / side, side));
        backward_pass(&target[i], net, learning_rate);
    }
```

`inr_learning_rate()` lowers the step size in a straight line, from about 0.5 to
0.01:

```c
    return 0.5 - 0.49 * epoch / total_epochs;
```

The error is reported as the *mean squared error* (MSE), which is the loss
averaged over the pixels.

**Try it.** Look at the MSE lines from the demo:

```bash
./build/inr | grep MSE
```

```text
Epoch 0   MSE 0.138898
Epoch 200   MSE 0.008534
Epoch 1000   MSE 0.004658
Epoch 3000   MSE 0.001499
```

To read an MSE, take the square root and multiply by 255. The result is the
typical error in gray levels: about 95 levels at the start and 10 at the end.

An MSE of 0.139 is a useful landmark. You would get about the same by painting
every pixel the heart's average gray. An error near that level means that the
network has learned almost nothing about the picture.

Most of the improvement comes early, followed by a long tail. By the end there
have been 3,000 × 1,024, or about three million, updates to 59 numbers.

### A test for memorization

Did the network learn a shape, or only a list of answers? Hide some pixels
during training and ask for them afterwards:

```bash
./build/inr --missing | grep MSE
```

```text
Epoch 0   MSE 0.138898   held-out MSE 0.133487
Epoch 200   MSE 0.011151   held-out MSE 0.015119
Epoch 1000   MSE 0.008152   held-out MSE 0.011581
Epoch 3000   MSE 0.002182   held-out MSE 0.003190
```

The `held-out` column covers only the 307 pixels that the network never saw. Its
error is higher than the overall error but far below 0.139. The network fills
the gaps from the surrounding shape, because 59 numbers cannot hold 717
unrelated answers.

## Step 6: Help the network see detail

**Theory.** The heart is an easy picture because it is mostly smooth. Small
networks learn slow changes across the image much more easily than fast ones, a
tendency known as *spectral bias*. The rings that you saved in step 3 change
from black to white and back about every five pixels. Try them with raw `x, y`
inputs, using a larger network of 463 parameters:

```bash
./build/inr compress build/rings.pgm models/rings-raw.model \
    --hidden 24,15 --frequencies 0 --bits 64
```

The MSE at epoch 3,000 is 0.127, no better than painting the average gray. The
network has given up and outputs a flat color.

The remedy is *positional encoding*. Alongside `x` and `y`, give the network
waves that already vary quickly across the image:

```text
sin(2πx), cos(2πx), sin(2πy), cos(2πy)      1 cycle across the image
sin(4πx), cos(4πx), sin(4πy), cos(4πy)      2 cycles
sin(8πx), cos(8πx), sin(8πy), cos(8πy)      4 cycles
...
```

The network no longer has to build fast changes from slow ones. It only has to
mix the waves it is given. The waves cost nothing in the file because the
decoder can recompute them from the coordinates. Only the extra first-layer
weights take up space.

**Code.** `inr_predict()` adds the waves before each forward pass.

```c
    double input[2 + 4 * INR_MAX_FREQUENCIES] = {x, y};
    const double turn = 2.0 * acos(-1.0);
    for (int k = 0; 2 + 4 * k < net->layer_sizes[0]; k++) {
        double scale = turn * (double)(1 << k);
        input[2 + 4 * k] = sin(scale * x);
        input[3 + 4 * k] = cos(scale * x);
        input[4 + 4 * k] = sin(scale * y);
        input[5 + 4 * k] = cos(scale * y);
    }
    forward_pass(input, net);
    return net->activations[net->num_layers - 1][0];
```

Notice the loop condition. The number of frequencies is not stored anywhere. It
follows from the size of the input layer, which is `2 + 4 × frequencies`, so the
decoder can work it out from the file.

**Try it.** Give the rings three frequencies and a slightly smaller network, for
a total of 457 parameters:

```bash
./build/inr compress build/rings.pgm models/rings-waves.model \
    --hidden 16,12 --frequencies 3 --bits 64
```

The MSE falls to 0.0008, more than 150 times lower for about the same number of
parameters.

![Three panels: concentric black and white rings, a flat gray square, and rings nearly identical to the first](screenshots/image-encoding.png)

*Left to right: the original rings, the network with raw coordinates, and the
network with three frequencies.*

## Step 7: Write the file

**Theory.** So far each parameter has been a 64-bit double. The 457-parameter
network would take 3,684 bytes in that form, more than three times the size of
the image. But a weight does not need 64 bits to be useful. *Quantization*
rounds each one to a small integer.

With `B` bits, use the integers from `-(2^(B-1) - 1)` to `2^(B-1) - 1`. For 8
bits that is -127 to 127. One scale factor per weight matrix or bias vector maps
the largest value onto the largest integer:

```text
scale  = largest |w| / (2^(B-1) - 1)
stored = round(w / scale)
loaded = stored × scale
```

Rounding moves each weight by at most half a scale step. Each bit you remove
roughly doubles that error.

**Code.** [model_io.c](../src/io/model_io.c) computes the scale and rounds each
value:

```c
    return (float)(largest / ((1 << (bits - 1)) - 1));
```

```c
    double level = round(value / scale);
    return (int32_t)fmax(-limit, fmin(limit, level));
```

`write_bits()` then packs the integers without gaps. This matters for sizes that
do not fill whole bytes. At 6 bits, four parameters fit in three bytes.

Training always uses doubles. The rounding happens only when the file is
written.

**Try it.** Compress the heart with the default settings, which are three
frequencies, hidden layers of 16 and 12, and 8 bits:

```bash
./build/inr compress build/heart.pgm models/heart8.model
```

The run ends with these lines:

```text
Epoch 3000   MSE 0.000023
Saved models/heart8.model: 513 bytes at 8 bits, MSE 0.000052
Compression ratio: 1024 raw bytes / 513 model bytes = 2.00:1
```

The first MSE belongs to the trained network in memory. The second is measured
after loading the file back, so it includes the rounding. It is the one that
matters to whoever receives the file.

### Read the file byte by byte

```bash
xxd -l 64 models/heart8.model
```

```text
00000000: 454e 454e 0200 0000 0400 0000 0e00 0000  ENEN............
00000010: 1000 0000 0c00 0000 0100 0000 0800 0000  ................
00000020: 0cfa 683d 8ad9 1c3d 7502 493d 9d53 c83c  ..h=...=u.I=.S.<
00000030: 9d5c 663c 1e6a b33c eb03 fffb f9f7 0801  .\f<.j.<........
```

Multi-byte values are stored with the lowest byte first on common machines, so
`0e00 0000` is 14.

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 4 | The letters `ENEN` identify the format |
| 4 | 4 | Format version 2, reduced precision |
| 8 | 4 | 4 layers |
| 12 | 16 | Layer sizes 14, 16, 12, 1 |
| 28 | 4 | 8 bits per parameter |
| 32 | 24 | Six float scales: three weight matrices, then three bias vectors |
| 56 | 457 | The parameters, one byte each at 8 bits |

The first parameter is `eb`, which is -21 as a signed byte. The first scale is
about 0.0569, so the weight loads as `-21 × 0.0569 = -1.194`. The trained value
was -1.185.

`load_net_checked()` reads this back. It checks the header, the layer sizes and
the file's exact length before it allocates anything, so a damaged file is
rejected instead of decoded into noise.

### Find the limit

Repeat the command with `--bits` set to different values. The network trains the
same way each time, so only the rounding changes.

| Bits | File size | Ratio | MSE of the file |
|---:|---:|---:|---:|
| 64 | 3,684 | 0.28:1 | 0.000023 |
| 16 | 970 | 1.06:1 | 0.000023 |
| 8 | 513 | 2.00:1 | 0.000052 |
| 6 | 399 | 2.57:1 | 0.000446 |
| 4 | 285 | 3.59:1 | 0.004737 |
| 3 | 228 | 4.49:1 | 0.028598 |
| 2 | 171 | 5.99:1 | 0.139711 |

![Five hearts from left to right: the original, a nearly identical copy, one with blurred streaks, a ragged shape with three points, and two separate blobs](screenshots/image-precision.png)

*Left to right: the original, then files saved at 8, 4, 3 and 2 bits.*

Going from 64 bits to 16 changes nothing visible. Below 6 bits the picture falls
apart. At 4 bits there are only 15 levels, and one large weight stretches the
scale for its whole matrix. In this file, about half of the first matrix's 224
weights round to zero.

This gives you a real choice about how to spend a fixed number of bytes. Here
are three ways to fill roughly 500 bytes with the same heart:

| Options | Parameters | Bytes | MSE of the file |
|---|---:|---:|---:|
| `--hidden 4,5 --frequencies 1 --bits 64` | 59 | 500 | 0.001162 |
| `--hidden 16,12 --frequencies 3 --bits 8` | 457 | 513 | 0.000052 |
| `--hidden 24,20 --frequencies 3 --bits 4` | 881 | 497 | 0.004531 |

A few exact numbers lose to many approximate ones, but only while the rounding
stays small enough for the network to survive it.

## Step 8: Decompress at any size

**Theory.** To decompress, ask the network for every pixel. No training is
involved and the original is not needed, so this is very fast.

The network is a function of continuous coordinates, so nothing limits you to
the original grid. You can ask for the brightness *between* two pixels. The
network invents a plausible value there. It does not recover detail that was
never in the image.

**Code.** `inr_decode()` is the entire decompressor:

```c
    for (int i = 0; i < side * side; i++) {
        image[i] = inr_predict(net, pixel_coordinate(i % side, side),
                               pixel_coordinate(i / side, side));
        if (!isfinite(image[i])) {
            return -1;
        }
    }
```

**Try it.** Decode the same file at its original size and at eight times the
width and height:

```bash
./build/inr decompress models/heart8.model build/heart-32.pgm --size 32
./build/inr decompress models/heart8.model build/heart-256.pgm --size 256
```

You pass `--size` because the file does not store it.

### When a lower error is worse

Now train with five frequencies and decode that at 256×256 too:

```bash
./build/inr compress build/heart.pgm models/heart5f.model --frequencies 5 --bits 64
./build/inr decompress models/heart5f.model build/heart5f-256.pgm --size 256
```

Its MSE is 0.000009, the lowest in this tutorial. Yet the enlarged picture is
covered in ripples.

![Three panels: a blocky 32 by 32 heart, a smooth enlarged heart, and an enlarged heart with a ragged outline and a pattern of ripples](screenshots/image-interpolation.png)

*Left to right: the original pixels, then 256×256 decodes from three and five
frequencies, both stored at 64 bits.*

The fifth wave has 16 cycles across the image. With 32 pixels there are 31 gaps
between them, and a wave needs more than two gaps per cycle to be sampled
faithfully. The limit is therefore 15.5 cycles. The fifth wave is just past it,
so the network can use the wave to fit the pixels while it does something quite
different in between.

The MSE cannot show this because it only looks at the pixels. Use the
frequencies that your image needs, and no more. At 64×64 the limit is 31.5
cycles, so the fifth wave is safe there.

## Step 9: Follow the browser app

The browser page runs the same C code, compiled to WebAssembly. Serve it and
open <http://localhost:8080/inr.html>:

```bash
python3 -m http.server 8080 --directory webapp
```

![The image compression page, showing the original, trained and saved versions of a cat beside the settings and an error curve](screenshots/image-compression.png)

JavaScript handles the controls and the drawing. C does all of the network's
arithmetic. [inr_api.c](../src/web/inr_api.c) is the thin layer between them:

```text
inr_app.js                    inr_api.c              shared C code
startModel()              ->  inr_web_start()    ->  create_net()
train(), once per frame   ->  inr_web_train()    ->  inr_train_epoch(), inr_decode()
writeFile()               ->  inr_web_save()     ->  save_net_bits(), load_net_checked()
paintOutput()             ->  inr_web_pixel()        reads the decoded image
```

**Choose an image.** `imageBrightness()` draws your picture onto a small canvas,
fits it to 32×32 or 64×64 on black, and converts each pixel to gray:

```js
        return (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255;
```

The weights reflect how bright each color looks to the eye. The picture never
leaves the browser.

**Train without freezing the page.** Browsers run scripts and drawing on the
same thread, so a loop over 3,000 epochs would lock up the page. `train()`
instead runs a few epochs, draws the result, and asks the browser to call it
again for the next frame:

```js
        const reached = wasm._inr_web_train(count);
```

It measures how long an epoch takes and picks a `count` that fits in about 12
milliseconds. **Finish without animation** raises that to 40 and redraws less
often.

**Save, then show the truth.** When training ends, `inr_web_save()` writes the
file, loads it back into a second network, and decodes that one:

```c
    stored = load_net_checked(path, inr_accepts_shape);
    if (!stored || inr_decode(stored, images[STORED], side) != 0) {
```

This is why the page shows three pictures. **Original** is the target, **Trained
network** is the double-precision network in memory, and **Saved file** is what
someone else would decode.

**Try it.** Choose the **457 params · 8-bit** preset, which is the network from
step 7. Each of these repeats an earlier step:

1. Click **Use random shape** until you get the spiral. Set **Positional
   encoding** to 0 and compress, then set it to 3 and compress again (step 6).
2. After training, change **Weight precision in the file** from 8 bits to 4. The
   saved picture changes at once, without retraining, because precision affects
   only the file (step 7).
3. Turn on **Drop 30% of the pixels** and watch the second line on the error
   curve (step 5).

Your numbers will differ from the terminal's because the browser build has a
different random number generator.

## Is this a good way to compress images?

For pictures this small, not really. Compare it with a general-purpose
compressor:

```bash
gzip -9 -c build/heart.pgm | wc -c
gzip -9 -c build/rings.pgm | wc -c
```

`gzip` stores the heart in 281 bytes and the rings in 551, and restores both
exactly. The 8-bit network takes 513 bytes for either one and is only
approximate. It also takes seconds to compress, and the recipient needs the
decoder. The project's ratios count one byte per raw pixel and do not include
the decoder program.

What the method shows is that a network's weights can hold a particular piece of
data, at a size and precision you choose, and that the result can be queried at
any coordinate. The same idea is used for 3D scenes, sound and video, where a
grid of samples would be far larger.

## Exercises

1. **Smallest acceptable file.** Find the smallest file for `heart.pgm` with a
   saved MSE below 0.0005. The table in step 7 has one at 399 bytes. Can you
   beat it by changing the hidden layers as well as the bits?
2. **Break the learning rate.** Make `inr_learning_rate()` return a constant
   0.5, rebuild with `make build/inr`, and compare the final MSE. Then try a constant 0.01.
3. **Stop shuffling.** Remove the call to `shuffle_training_order()` from
   `inr_train_epoch()` and see what row order does to the error.
4. **Use your own photo.** The [README](../README.md#compress-your-own-image)
   shows how to convert one to PGM. Photos have detail everywhere, so expect to
   need more parameters than the heart.
5. **Train for the rounding.** Files at 4 bits are poor because the network never
   sees the rounding during training. [NOTES.md](NOTES.md) outlines a fix called
   quantization-aware training. It is not implemented yet.

## Further reading

- [How the UCI Digits Classifier Works](DIGITS.md) covers the repository's other
  task, using the same network code.
- [COIN: COmpression with Implicit Neural representations](https://arxiv.org/abs/2103.03123)
  applies this approach to full-size images.
- [Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains](https://arxiv.org/abs/2006.10739)
  explains why the waves in step 6 work.
- [Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661)
  takes another route and replaces the sigmoid itself with a sine.
