#ifndef NN_H
#define NN_H

/* weights[layer] and biases[layer] lead from layer to layer + 1, so there is
 * one fewer of each than there are layers. activations[layer] and
 * deltas[layer] belong to the neurons of layer itself. */
typedef struct {
    int num_layers;
    int *layer_sizes;
    double **weights;      /* weights[layer][source * destination_count + destination] */
    double **biases;       /* biases[layer][destination] */
    double **activations;  /* Neuron outputs. Layer zero holds the input. */
    double **deltas;       /* Negative loss gradients for the weighted sums. */
} Net;

/* Hidden layers use sigmoid. One output predicts a scalar in [0, 1] via
 * sigmoid. Two or more outputs hold softmax class probabilities. */
void forward_pass(const double *inputs, Net *net);

/* One SGD step using the last forward pass. A scalar target uses squared
 * error, a one-hot target uses cross-entropy. Use a finite positive rate. */
void backward_pass(const double *target, Net *net, double learning_rate);

#endif
