#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "model.h"
#include "nn.h"

static double example_loss(Net *net, const double *input, const double *target) {
    forward_pass(input, net);
    int output_layer = net->num_layers - 1;
    const double *output = net->activations[output_layer];
    if (net->layer_sizes[output_layer] == 1) {
        double error = output[0] - target[0];
        return error * error;
    }
    double loss = 0.0;
    for (int i = 0; i < net->layer_sizes[output_layer]; i++) {
        loss -= target[i] * log(output[i]);
    }
    return loss;
}

/* Change one parameter at a time and estimate the slope of the loss. */
static int check_gradients(Net *net, const double *input, const double *target,
                           double *parameters, const double *updated,
                           size_t count) {
    const double step = 1e-5;
    for (size_t index = 0; index < count; index++) {
        double original = parameters[index];
        parameters[index] = original + step;
        double plus = example_loss(net, input, target);
        parameters[index] = original - step;
        double minus = example_loss(net, input, target);
        parameters[index] = original;

        double numerical_gradient = (plus - minus) / (2.0 * step);
        /* With a learning rate of 1, the update subtracts the gradient. */
        double backward_gradient = original - updated[index];
        double error = fabs(numerical_gradient - backward_gradient);
        if (!isfinite(error) || error >= 1e-7) {
            fprintf(stderr, "Parameter %zu has numerical gradient %.9g "
                    "and backpropagation gradient %.9g\n",
                    index, numerical_gradient, backward_gradient);
            return -1;
        }
    }
    return 0;
}

static int check_network(int output_size, const double *target) {
    /* Two hidden layers exercise the chain rule across multiple connections. */
    int hidden_sizes[] = {4, 2};
    Config config = {
        .input_size = 3,
        .output_size = output_size,
        .num_hidden_layers = 2,
        .hidden_layer_sizes = hidden_sizes,
    };
    const double input[] = {0.15, 0.35, 0.55};

    srand(17);
    Net *net = create_net(&config);
    Net *updated = clone_net(net);
    if (!net || !updated) {
        free_net(net);
        return EXIT_FAILURE;
    }

    /* Keep the original parameters for the independent numerical check. */
    forward_pass(input, updated);
    backward_pass(target, updated, 1.0);

    int status = EXIT_SUCCESS;
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        size_t destinations = (size_t)net->layer_sizes[layer + 1];
        size_t weights = (size_t)net->layer_sizes[layer] * destinations;
        if (check_gradients(net, input, target, net->weights[layer],
                            updated->weights[layer], weights) != 0 ||
            check_gradients(net, input, target, net->biases[layer],
                            updated->biases[layer], destinations) != 0) {
            fprintf(stderr, "Gradient check failed for layer %d\n", layer);
            status = EXIT_FAILURE;
            break;
        }
    }
    free_net(updated);
    free_net(net);
    return status;
}

int main(void) {
    const double one_hot[] = {0.0, 1.0, 0.0};
    const double brightness = 0.35;
    if (check_network(3, one_hot) != EXIT_SUCCESS ||
        check_network(1, &brightness) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    puts("All classification and regression gradients match numerical derivatives.");
    return EXIT_SUCCESS;
}
