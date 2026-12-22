#include <math.h>
#include <string.h>

#include "nn.h"

/*
 * One training example takes two passes. forward_pass() stores each layer's
 * activations. backward_pass() uses them to compute the deltas and update
 * the weights and biases.
 *
 * Each row of weights[layer] holds one source neuron's outgoing weights.
 * With next_size destinations, the weight from i to j is at i * next_size + j.
 * Each destination j also has its own bias, biases[layer][j].
 */

/* This two-branch form is sigmoid(x) without overflowing exp() at extremes. */
static double sigmoid(double value) {
    if (value >= 0.0) {
        return 1.0 / (1.0 + exp(-value));
    }
    double exponential = exp(value);
    return exponential / (1.0 + exponential);
}

static double sigmoid_derivative(double activation) {
    /* For a = sigmoid(x), the derivative is a * (1 - a). */
    return activation * (1.0 - activation);
}

/* Convert logits to probabilities in place:
 * p_j = exp(z_j - max(z)) / sum_k(exp(z_k - max(z))).
 * Subtracting the maximum preserves the result and prevents exp overflow. */
static void softmax(double *logits, size_t count) {
    double largest_logit = logits[0];
    for (size_t class_id = 1; class_id < count; class_id++) {
        if (logits[class_id] > largest_logit) {
            largest_logit = logits[class_id];
        }
    }

    double total = 0.0;
    for (size_t class_id = 0; class_id < count; class_id++) {
        logits[class_id] = exp(logits[class_id] - largest_logit);
        total += logits[class_id];
    }
    for (size_t class_id = 0; class_id < count; class_id++) {
        logits[class_id] /= total;
    }
}

/* --- Forward propagation ---------------------------------------------- */

/*
 * Move one example from the input layer to the output layer.
 *
 * For each destination neuron j, the affine part is
 *
 *     z_j = bias_j + sum_i(activation_i * weight_ij)
 *
 * Hidden layers store sigmoid(z_j). At the output, apply sigmoid to a
 * single score for regression or softmax to a vector of class scores.
 */
void forward_pass(const double *inputs, Net *net) {
    /* Layer zero is data, not a computed layer. */
    memcpy(net->activations[0], inputs,
           sizeof(double) * (size_t)net->layer_sizes[0]);

    int output_layer = net->num_layers - 1;
    for (int layer = 0; layer < output_layer; layer++) {
        size_t source_count = (size_t)net->layer_sizes[layer];
        size_t destination_count = (size_t)net->layer_sizes[layer + 1];
        const double *source_activations = net->activations[layer];
        double *destination_activations = net->activations[layer + 1];
        const double *weights = net->weights[layer];

        for (size_t destination = 0; destination < destination_count; destination++) {
            double weighted_sum = net->biases[layer][destination];
            for (size_t source = 0; source < source_count; source++) {
                /* Cast sizes before multiplying: a dense matrix can contain
                 * more entries than a signed int can index. */
                size_t weight_index = source * destination_count + destination;
                weighted_sum += source_activations[source] * weights[weight_index];
            }
            destination_activations[destination] = layer + 1 == output_layer
                ? weighted_sum
                : sigmoid(weighted_sum);
        }
    }

    double *output = net->activations[output_layer];
    int output_size = net->layer_sizes[output_layer];
    if (output_size == 1) {
        output[0] = sigmoid(output[0]);
    } else {
        softmax(output, (size_t)output_size);
    }
}

/* --- Backpropagation --------------------------------------------------- */

/*
 * Learn from the example most recently passed through forward_pass().
 *
 * Delta is the negative loss gradient with respect to each weighted sum.
 * For a sigmoid prediction p and squared error (target - p)^2:
 *
 *     output_delta = 2 * (target - p) * p * (1 - p)
 *
 * For softmax plus cross-entropy:
 *
 *     output_delta_j = target_j - probability_j
 *
 * The chain rule moves that signal backward through each sigmoid hidden layer:
 *
 *     hidden_delta_i = a_i * (1 - a_i) * sum_j(weight_ij * next_delta_j)
 *
 * Finally SGD takes one step toward lower loss:
 *
 *     weight_ij += learning_rate * a_i * next_delta_j
 *     bias_j      += learning_rate * next_delta_j
 */
void backward_pass(const double *target, Net *net, double learning_rate) {
    int output_layer = net->num_layers - 1;
    int output_size = net->layer_sizes[output_layer];

    /* 1. Compute the output deltas for the chosen loss. */
    if (output_size == 1) {
        double prediction = net->activations[output_layer][0];
        net->deltas[output_layer][0] =
            2.0 * (target[0] - prediction) * sigmoid_derivative(prediction);
    } else {
        for (int output = 0; output < output_size; output++) {
            net->deltas[output_layer][output] =
                target[output] - net->activations[output_layer][output];
        }
    }

    /*
     * 2. Propagate the error backward using the ORIGINAL weights. Updating a
     * weight here would change the gradients of earlier layers. The raw input
     * layer has no parameters feeding into it, so it needs no delta.
     */
    for (int layer = output_layer - 1; layer >= 1; layer--) {
        size_t source_count = (size_t)net->layer_sizes[layer];
        size_t destination_count = (size_t)net->layer_sizes[layer + 1];
        const double *weights = net->weights[layer];
        const double *next_deltas = net->deltas[layer + 1];
        for (size_t source = 0; source < source_count; source++) {
            double error = 0.0;
            for (size_t destination = 0; destination < destination_count; destination++) {
                size_t weight_index = source * destination_count + destination;
                error += next_deltas[destination] * weights[weight_index];
            }
            net->deltas[layer][source] =
                error * sigmoid_derivative(net->activations[layer][source]);
        }
    }

    /* 3. Apply SGD once all deltas are ready. Because delta is the NEGATIVE
     * gradient, += moves parameters toward lower loss. */
    for (int layer = 0; layer < output_layer; layer++) {
        size_t source_count = (size_t)net->layer_sizes[layer];
        size_t destination_count = (size_t)net->layer_sizes[layer + 1];
        const double *source_activations = net->activations[layer];
        const double *next_deltas = net->deltas[layer + 1];
        double *weights = net->weights[layer];
        for (size_t source = 0; source < source_count; source++) {
            for (size_t destination = 0; destination < destination_count; destination++) {
                size_t weight_index = source * destination_count + destination;
                weights[weight_index] += learning_rate * next_deltas[destination] *
                                         source_activations[source];
            }
        }
        for (size_t destination = 0; destination < destination_count; destination++) {
            net->biases[layer][destination] +=
                learning_rate * next_deltas[destination];
        }
    }
}
