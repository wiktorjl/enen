#ifndef MODEL_INTERNAL_H
#define MODEL_INTERNAL_H

#include "nn.h"

#define MAX_MODEL_LAYERS 128
#define MAX_LAYER_SIZE 1000000

/* Construction, cloning and loading all need the same storage. The caller
 * must fill every weight before using the network. */
Net *allocate_net(const int *layer_sizes, int num_layers);

#endif
