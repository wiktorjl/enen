#include <math.h>

#include "inr_image.h"
#include "training.h"

/* Narrow the first hidden layer to pay for four extra input features. */
int inr_raw_shape[4] = {2, 6, 5, 1};
int inr_positional_shape[4] = {6, 4, 5, 1};

/* Two round lobes above a tapered point, measured in units of a 32-pixel
 * grid. Soften the edge over about one pixel, shade from top to bottom,
 * then round to 8-bit grayscale before normalizing to [0, 1]. */
double inr_heart(int column, int row, int side) {
    double unit = 32.0 / side;
    double x = fabs((column + 0.5) * unit - 0.5 - 15.5);
    double y = (row + 0.5) * unit - 0.5 - 15.5;
    double edge = (14.0 - 1.1 * x - y) / 1.5;
    if (y < 0.0 && (y < -5.0 || x > 7.0)) {
        edge = 7.5 - hypot(x - 7.0, y + 5.0);
    }
    double coverage = fmin(1.0, fmax(0.0, 0.5 + 0.75 * edge / unit));
    return round(255.0 * coverage * (0.72 - 0.02 * y)) / 255.0;
}

int inr_parameter_count(const Net *net) {
    int parameters = 0;
    for (int layer = 1; layer < net->num_layers; layer++) {
        /* Each neuron has one weight per input and one bias. */
        parameters += (net->layer_sizes[layer - 1] + 1) * net->layer_sizes[layer];
    }
    return parameters;
}

int inr_input_size(int frequencies) {
    return 2 + 4 * frequencies;
}

int inr_accepts_shape(const int *layer_sizes, int num_layers) {
    if (num_layers != 4 || layer_sizes[3] != 1 || (layer_sizes[0] - 2) % 4 != 0 ||
        layer_sizes[0] < 2 || layer_sizes[0] > inr_input_size(INR_MAX_FREQUENCIES)) {
        return 0;
    }
    for (int layer = 1; layer <= 2; layer++) {
        if (layer_sizes[layer] < 1 || layer_sizes[layer] > INR_MAX_HIDDEN) {
            return 0;
        }
    }
    return 1;
}

double inr_predict(Net *net, double x, double y) {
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
}

static double pixel_coordinate(int index, int side) {
    return (double)index / (side - 1);
}

/* Decompression only needs the model and the grid dimensions. */
int inr_decode(Net *net, double *image, int side) {
    for (int i = 0; i < side * side; i++) {
        image[i] = inr_predict(net, pixel_coordinate(i % side, side),
                               pixel_coordinate(i / side, side));
        if (!isfinite(image[i])) {
            return -1;
        }
    }
    return 0;
}

double inr_mse(const double *image, const double *target,
               const int *indices, int count) {
    double sum = 0.0;
    for (int j = 0; j < count; j++) {
        int i = indices[j];
        double error = image[i] - target[i];
        sum += error * error;
    }
    return sum / count;
}

double inr_learning_rate(int epoch, int total_epochs) {
    return 0.5 - 0.49 * epoch / total_epochs;
}

void inr_train_epoch(Net *net, const double *target, int *order, int samples,
                     double learning_rate, int side) {
    shuffle_training_order(order, samples);
    for (int j = 0; j < samples; j++) {
        int i = order[j];
        /* Forward pass: backward_pass() uses the activations this leaves in net. */
        inr_predict(net, pixel_coordinate(i % side, side), pixel_coordinate(i / side, side));
        backward_pass(&target[i], net, learning_rate);
    }
}
