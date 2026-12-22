#include <float.h>
#include <math.h>
#include <string.h>

#include "evaluation.h"

int argmax(const double *values, int count) {
    int maximum = 0;
    for (int index = 1; index < count; index++) {
        if (values[index] > values[maximum]) {
            maximum = index;
        }
    }
    return maximum;
}

int predict_class(const double *inputs, Net *net) {
    forward_pass(inputs, net);
    int output_layer = net->num_layers - 1;
    return argmax(net->activations[output_layer], net->layer_sizes[output_layer]);
}

ClassificationMetrics evaluate_classifier(double **inputs, double **targets,
                                            int num_samples, Net *net,
                                            int *confusion_matrix) {
    /* Prediction updates the activations. Weights and biases stay fixed. */
    ClassificationMetrics metrics = {0, num_samples, 0.0};
    int output_layer = net->num_layers - 1;
    int num_classes = net->layer_sizes[output_layer];
    if (confusion_matrix) {
        memset(confusion_matrix, 0,
               sizeof(*confusion_matrix) * (size_t)num_classes *
                   (size_t)num_classes);
    }

    for (int sample = 0; sample < num_samples; sample++) {
        int predicted = predict_class(inputs[sample], net);
        int actual = argmax(targets[sample], num_classes);
        if (predicted == actual) {
            metrics.correct++;
        }
        if (confusion_matrix) {
            confusion_matrix[(size_t)actual * (size_t)num_classes +
                             (size_t)predicted]++;
        }
        double probability = net->activations[output_layer][actual];
        /* Cross-entropy for a one-hot target is -log(P(actual class)). The
         * floor avoids log(0) if softmax underflows to zero. */
        metrics.cross_entropy -= log(probability > DBL_MIN ? probability : DBL_MIN);
    }
    if (num_samples > 0) {
        metrics.cross_entropy /= num_samples;
    }
    return metrics;
}
