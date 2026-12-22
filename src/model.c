#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "model_internal.h"

/* Equal weights would give every hidden neuron in a layer the same gradient,
 * so they would never learn different features. Random weights break the tie.
 * Xavier uniform draws from [-sqrt(6/(in+out)), +sqrt(6/(in+out))], a range
 * that keeps signals at a similar scale from layer to layer. */
static double xavier_weight(int fan_in, int fan_out) {
    double limit = sqrt(6.0 / (fan_in + fan_out));
    double unit = (double)rand() / (double)RAND_MAX;
    return limit * (2.0 * unit - 1.0);
}

Net *create_net(const Config *config) {
    if (!config || config->num_hidden_layers < 1 ||
        config->num_hidden_layers > MAX_MODEL_LAYERS - 2 ||
        !config->hidden_layer_sizes) {
        fprintf(stderr, "Invalid network configuration\n");
        return NULL;
    }

    /* Turn input + hidden + output sizes into one uniform layer-size array. */
    int num_layers = config->num_hidden_layers + 2;
    int layer_sizes[MAX_MODEL_LAYERS];
    layer_sizes[0] = config->input_size;
    for (int layer = 0; layer < config->num_hidden_layers; layer++) {
        layer_sizes[layer + 1] = config->hidden_layer_sizes[layer];
    }
    layer_sizes[num_layers - 1] = config->output_size;

    Net *net = allocate_net(layer_sizes, num_layers);
    if (!net) {
        return NULL;
    }

    /* Biases can start at zero because the weights already differ. */
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        int source_count = net->layer_sizes[layer];
        int destination_count = net->layer_sizes[layer + 1];
        size_t weight_count = (size_t)source_count * (size_t)destination_count;
        for (size_t index = 0; index < weight_count; index++) {
            net->weights[layer][index] =
                xavier_weight(source_count, destination_count);
        }
    }
    return net;
}

Net *clone_net(const Net *original) {
    if (!original) {
        return NULL;
    }
    Net *copy = allocate_net(original->layer_sizes, original->num_layers);
    if (!copy) {
        return NULL;
    }
    /* The copy gets its own activations and deltas. */
    for (int layer = 0; layer < original->num_layers - 1; layer++) {
        int source_count = original->layer_sizes[layer];
        int destination_count = original->layer_sizes[layer + 1];
        size_t weight_count = (size_t)source_count * (size_t)destination_count;
        memcpy(copy->weights[layer], original->weights[layer],
               sizeof(double) * weight_count);
        memcpy(copy->biases[layer], original->biases[layer],
               sizeof(double) * (size_t)destination_count);
    }
    return copy;
}

int net_matches_dimensions(const Net *net, int input_size, int num_classes) {
    if (!net) {
        return 0;
    }
    return net->layer_sizes[0] == input_size &&
           net->layer_sizes[net->num_layers - 1] == num_classes;
}

static int valid_architecture(const int *layer_sizes, int num_layers) {
    if (!layer_sizes || num_layers < 2 || num_layers > MAX_MODEL_LAYERS) {
        return 0;
    }
    for (int layer = 0; layer < num_layers; layer++) {
        if (layer_sizes[layer] <= 0 || layer_sizes[layer] > MAX_LAYER_SIZE) {
            return 0;
        }
    }
    return 1;
}

/* Allocate every array, but leave learned weights for the caller to fill. */
Net *allocate_net(const int *layer_sizes, int num_layers) {
    if (!valid_architecture(layer_sizes, num_layers)) {
        fprintf(stderr, "Invalid network architecture\n");
        return NULL;
    }

    Net *net = calloc(1, sizeof(*net));
    if (!net) {
        perror("Failed to allocate network");
        return NULL;
    }
    net->num_layers = num_layers;
    net->layer_sizes = malloc(sizeof(*net->layer_sizes) * (size_t)num_layers);
    net->weights = calloc((size_t)(num_layers - 1), sizeof(*net->weights));
    net->biases = calloc((size_t)(num_layers - 1), sizeof(*net->biases));
    net->activations = calloc((size_t)num_layers, sizeof(*net->activations));
    net->deltas = calloc((size_t)num_layers, sizeof(*net->deltas));
    if (!net->layer_sizes || !net->weights || !net->biases ||
        !net->activations || !net->deltas) {
        perror("Failed to allocate network arrays");
        free_net(net);
        return NULL;
    }
    memcpy(net->layer_sizes, layer_sizes,
           sizeof(*net->layer_sizes) * (size_t)num_layers);

    /* Activations and deltas are working memory, one vector per layer. */
    for (int layer = 0; layer < num_layers; layer++) {
        size_t layer_size = (size_t)layer_sizes[layer];
        net->activations[layer] = calloc(layer_size, sizeof(double));
        net->deltas[layer] = calloc(layer_size, sizeof(double));
        if (!net->activations[layer] || !net->deltas[layer]) {
            perror("Failed to allocate neuron arrays");
            free_net(net);
            return NULL;
        }
    }

    /* Each pair of adjacent layers has a dense weight matrix and one bias per
     * destination neuron. */
    for (int layer = 0; layer < num_layers - 1; layer++) {
        size_t source_count = (size_t)layer_sizes[layer];
        size_t destination_count = (size_t)layer_sizes[layer + 1];
        if (source_count > SIZE_MAX / destination_count ||
            source_count * destination_count > SIZE_MAX / sizeof(double)) {
            fprintf(stderr, "Network weight matrix is too large\n");
            free_net(net);
            return NULL;
        }
        net->weights[layer] = malloc(
            sizeof(double) * source_count * destination_count);
        net->biases[layer] = calloc(destination_count, sizeof(double));
        if (!net->weights[layer] || !net->biases[layer]) {
            perror("Failed to allocate network parameters");
            free_net(net);
            return NULL;
        }
    }
    return net;
}

void free_net(Net *net) {
    if (!net) {
        return;
    }
    if (net->activations) {
        for (int layer = 0; layer < net->num_layers; layer++) {
            free(net->activations[layer]);
        }
    }
    if (net->deltas) {
        for (int layer = 0; layer < net->num_layers; layer++) {
            free(net->deltas[layer]);
        }
    }
    if (net->weights) {
        for (int layer = 0; layer < net->num_layers - 1; layer++) {
            free(net->weights[layer]);
        }
    }
    if (net->biases) {
        for (int layer = 0; layer < net->num_layers - 1; layer++) {
            free(net->biases[layer]);
        }
    }
    free(net->activations);
    free(net->deltas);
    free(net->weights);
    free(net->biases);
    free(net->layer_sizes);
    free(net);
}
