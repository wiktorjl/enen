#ifndef TRAINING_H
#define TRAINING_H

#include "nn.h"

/* Train for whole epochs, taking one gradient step per example. */
int train_classifier(double **inputs, double **targets, int num_samples,
                     Net *net, int epochs, double learning_rate);

/* Both the full training loop and the browser shuffle sample indices in place. */
void shuffle_training_order(int *order, int count);

#endif
