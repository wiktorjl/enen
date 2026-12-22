#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "training.h"

void shuffle_training_order(int *order, int count) {
    /* Fisher-Yates: swap each position with a random one at or before it. */
    for (int index = count - 1; index > 0; index--) {
        int replacement = rand() % (index + 1);
        int temporary = order[index];
        order[index] = order[replacement];
        order[replacement] = temporary;
    }
}

int train_classifier(double **inputs, double **targets, int num_samples,
                     Net *net, int epochs, double learning_rate) {
    if (!inputs || !targets || !net || num_samples <= 0 || epochs <= 0 ||
        !isfinite(learning_rate) || learning_rate <= 0.0) {
        return -1;
    }
    int *order = malloc(sizeof(*order) * (size_t)num_samples);
    if (!order) {
        perror("Failed to allocate training order");
        return -1;
    }
    for (int sample = 0; sample < num_samples; sample++) {
        order[sample] = sample;
    }

    /* Each epoch visits every sample once in a new random order.
     * SGD updates the parameters immediately after each prediction. */
    for (int epoch = 0; epoch < epochs; epoch++) {
        shuffle_training_order(order, num_samples);
        for (int position = 0; position < num_samples; position++) {
            int sample = order[position];
            forward_pass(inputs[sample], net);
            backward_pass(targets[sample], net, learning_rate);
        }
    }
    free(order);
    return 0;
}
