#ifndef NN_H
#define NN_H

typedef struct {
    int num_layers;
    int *layer_sizes;
    double **weights;      /* weights[layer][source * next_size + destination] */
    double **biases;       /* biases[layer][destination] */
    double **activations;  /* Neuron outputs. Layer zero holds the input. */
    double **deltas;       /* Negative loss gradients for the weighted sums. */
} Net;

/* Copy layer_sizes[0] inputs and compute sigmoid hidden activations.
 * The final layer holds the softmax class probabilities. */
void forward_pass(const double *inputs, Net *net);

/* Update weights and biases using the last forward pass and its one-hot target.
 * The learning rate must be finite and positive. */
void backward_pass(const double *target, Net *net, double learning_rate);

#endif
