# How the UCI Digits Classifier Works

This document follows the code in `src/` for one task: assigning an 8×8
grayscale image to one of ten digit classes. It covers the native programs. The
browser demo also trains on generated drawings, as described in
[webapp/README.md](../webapp/README.md). The repository's other task, storing an
image as a small network, is introduced in the
[main README](../README.md#compress-an-image-in-the-terminal).

## 1. Data and task

Each UCI optical-digits sample contains 64 pixel intensities and one class label.
The source files use integer intensities from 0 through 16. The committed model
inputs divide those intensities by 16, producing values in `[0, 1]`.

```text
x = [x0, x1, ..., x63],  where 0 <= xi <= 1
label in {0, 1, ..., 9}
```

[dataset.c](../src/io/dataset.c) converts the integer label into a one-hot
target. A sample labeled 3 gets the following vector.

```text
y = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```

This target is explicitly multiclass: all ten output neurons participate in the
same prediction.

The repository preserves the UCI split:

| Split | Raw file | Normalized file | Samples | Responsibility |
|---|---|---|---:|---|
| Training | `optdigits.tra` | `UCI_digits_train.csv` | 3,823 | Fit weights |
| Test | `optdigits.tes` | `UCI_digits_test.csv` | 1,797 | Final evaluation only |

The [`gym` program](../src/cli/tune_hyperparameters.c) reserves every fifth
training row for validation. It never selects hyperparameters with the test set.

### Input validation

The loader requires exactly 64 numeric feature fields followed by one integer
label. It rejects:

- missing or extra fields;
- nonnumeric and nonfinite values;
- pixels outside `[0, 1]`;
- labels outside the configured class range;
- overlong lines and empty files.

Rejecting an entire malformed file is important. Silently accepting a short row
would leave uninitialized features, and accepting an invalid label would create
a target with no true class.

## 2. Network architecture

The default configuration builds this fully connected network:

```text
64 inputs -> 128 sigmoid units -> 64 sigmoid units -> 10-way softmax
```

[nn.h](../src/nn.h) defines the network and its working memory.

```c
typedef struct {
    int num_layers;
    int *layer_sizes;
    double **weights;
    double **biases;
    double **activations;
    double **deltas;
} Net;
```

`weights[layer]` and `biases[layer]` lead from `layer` to `layer + 1`, while
`activations[layer]` and `deltas[layer]` belong to `layer` itself. The weight from
neuron `source` in one layer to neuron `destination` in the next is stored in a
flat row-major matrix:

```c
weights[layer][source * destination_count + destination]
```

The names `source` and `destination` refer to the neurons on either side of a
connection, not to the network's input and output layers. Matrix dimensions and
indices use `size_t` so their multiplication does not overflow a signed `int`
for large networks.

The parameter count is:

```text
weights = 64*128 + 128*64 + 64*10 = 17,024
biases  = 128 + 64 + 10             =    202
total                                      17,226
```

[`create_net()`](../src/model.c) samples weights from the Xavier uniform range
`[-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))]`. Biases start at zero.
This keeps initial activation scales reasonable without embedding a preference
for any digit. The weights must differ: if they all started equal, every neuron
in a hidden layer would receive the same gradient and learn the same feature.

## 3. Forward propagation

For each hidden neuron `j`, [`forward_pass()`](../src/nn.c) calculates a
weighted sum and applies the sigmoid function.

```text
z_j = b_j + sum_i(a_i * w_ij)
a_j = sigmoid(z_j) = 1 / (1 + exp(-z_j))
```

The implementation uses separate positive and negative branches for sigmoid,
avoiding overflow when a weighted sum has large magnitude.

The output layer deliberately does not apply ten independent sigmoids. It first
computes ten logits and then applies softmax:

```text
p_k = exp(z_k - max(z)) / sum_j(exp(z_j - max(z)))
```

Subtracting the largest logit is numerically stable and does not change the
resulting distribution. The probabilities are positive and sum to one, so they
represent mutually exclusive digit classes. The prediction is:

```text
predicted_class = argmax_k(p_k)
```

Calling these outputs probabilities is justified by the normalization. They are
not guaranteed to be calibrated probabilities; calibration is a separate
empirical property.

## 4. Loss and backpropagation

For a one-hot target, categorical cross-entropy is the negative log-probability
assigned to the true digit:

```text
loss = -log(p_true)
```

The reported test or validation loss is the mean across samples. Accuracy and
cross-entropy answer different questions: accuracy only considers the winning
class, while cross-entropy also penalizes an uncertain or confidently wrong
distribution.

Softmax and cross-entropy simplify the derivative at the output. The usual loss
gradient with respect to a logit is `p - y`. The code stores `y - p` because its
update is written with `+=`:

```text
delta_output = y - p
weight += learning_rate * delta_output * previous_activation
```

For each hidden layer, the chain rule propagates the next layer's deltas through
the weights and multiplies by the sigmoid derivative:

```text
error_i = sum_j(delta_next_j * w_ij)
delta_i = error_i * a_i * (1 - a_i)
```

Only hidden and output deltas are needed. Computing a delta for the raw input
layer would not affect any parameter and is intentionally omitted.

[`backward_pass()`](../src/nn.c) computes output deltas, propagates hidden
deltas, then updates weights and biases. Every hidden delta must use the
same weights as the forward pass. Changing a weight before propagating through
it would differentiate a different network.
[test_gradients.c](../tests/test_gradients.c) checks this chain rule
independently by comparing every parameter's update against the
finite difference `(loss(w + h) - loss(w - h)) / (2h)` on a small network with
two hidden layers.

## 5. Stochastic training

[`train_classifier()`](../src/training.c) creates one array of sample indices,
shuffles it with the Fisher-Yates algorithm before every epoch, and processes
one sample at a time.

```text
for each epoch:
    shuffle(sample_order)
    for each sample in sample_order:
        forward_pass(sample)
        backward_pass(target)
```

The default learning rate and epoch count are configuration values, not hidden
constants. They were chosen from the ranges exposed by `gym`; different model
sizes can require different values.

## 6. Evaluation

[`evaluate_classifier()`](../src/evaluation.c) makes one forward pass per
sample and reports three measures.

- total and correct prediction counts;
- mean categorical cross-entropy;
- optionally, a `num_classes × num_classes` confusion matrix.

The confusion matrix uses actual classes as rows and predicted classes as
columns. Diagonal entries are correct classifications; an off-diagonal entry at
row 3, column 8 counts a true 3 predicted as an 8.

The three executable workflows keep their responsibilities separate:

| Program | Fits on | Selects with | Reports on |
|---|---|---|---|
| `digits` | Full training split | Configuration | Test split |
| `accuracy` | Full training split per run | Configuration | Test split |
| `gym` | Four fifths of training split | Remaining fifth | Validation slice |

`gym` clones one starting network for each candidate and resets the training
shuffle seed. Consequently, candidates differ by learning rate and epoch count,
not by an accidentally easier initialization or sample order. When `--load` is
used, the saved network is that common starting point, and `--validation CSV`
is required. The default validation slice is unsafe for a model produced by
`digits`, since `digits` has already fitted those rows. An explicit validation
file replaces that slice, while training uses the full configured training
dataset. Its features must not overlap either configured dataset, and the
caller must have withheld it from all earlier training of the saved model.
The test file is loaded only to detect overlap, never to score a tuning recipe.

## 7. Model persistence

[model_io.c](../src/io/model_io.c) reads and writes two versions of the model
file. The digit classifier saves version 1, which stores exact doubles in the
following order.

```text
32-bit magic value "ENEN"
32-bit version
32-bit layer count
32-bit size for each layer
all weight matrices as doubles
all bias vectors as doubles
```

Version 2 stores the same parameters with less precision. The image tools use it
to write smaller files. After the layer sizes it adds the number of bits per
parameter, followed by either 32-bit floats or packed integers of 2 to 16 bits
with one scale per weight matrix and bias vector. The comment at the top of
`model_io.c` gives the exact layout.

The loader bounds-checks layer counts and sizes, checks every read, and rejects
truncated files or trailing data. Allocation uses zero-initialized pointer
arrays, so cleanup is safe even if loading fails partway through. Before a model
is evaluated, its input width and class count must match the dataset config.

The format is intentionally small and educational. It stores native integer and
double representations, so it is not designed as a portable interchange format
between architectures with different byte order or floating-point formats.

Saving uses [atomic_file.c](../src/io/atomic_file.c) to create a unique
temporary file beside the final checkpoint. Only after every write and the
final close succeed does a rename replace the checkpoint. A failed save
preserves the previous model. A power loss can still interrupt disk writes.
The converter shares the same mechanism to protect earlier normalized CSVs.

## 8. Configuration

[config.c](../src/io/config.c) reads the experiment settings from
[digits.conf](../conf/digits.conf).

```ini
input_size=64
hidden_layers=128,64
output_size=10
learning_rate=0.05
epochs=25
train_dataset=datasets/UCI_digits_train.csv
test_dataset=datasets/UCI_digits_test.csv
```

All seven keys are required exactly once. Blank lines and lines beginning with
`#` are ignored. Unknown keys, duplicate keys, malformed numbers, empty paths,
and missing fields produce an error rather than an implicit default.

## 9. Building, testing, and regenerating data

Build every program and run the verification suite:

```bash
make all
make check
```

The tests verify both committed datasets, every represented class, normalized
features, one-hot targets, softmax normalization, finite-difference gradients,
loss reduction during training, model cloning, and a save/load round trip.
A child process with a file-size limit simulates a failed checkpoint write and
checks that the previous model survives unchanged. CLI tests check path aliases,
failed conversions, and separate validation data for saved-model tuning.
They also regenerate both normalized CSVs from the raw UCI files and compare
them byte for byte.

Train and evaluate the default classifier:

```bash
./build/digits
```

Evaluate the saved model:

```bash
./build/digits --load models/digits.model
./build/accuracy --load models/digits.model
```

Run repeated accuracy measurements or validation-based tuning:

```bash
./build/accuracy 10
./build/gym
```

Regenerate normalized data explicitly:

```bash
./build/convert_optdigits \
  datasets/optdigits.tra datasets/UCI_digits_train.csv \
  datasets/optdigits.tes datasets/UCI_digits_test.csv
```

## 10. Intentional limitations

This is a compact teaching implementation. It uses dense layers and per-sample
updates; it does not implement convolutions, minibatches, regularization,
adaptive optimizers, probability calibration, or a portable model container.
Those are useful extensions, but none is necessary to understand the complete
multiclass path implemented here.
