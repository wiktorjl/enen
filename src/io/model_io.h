#ifndef MODEL_IO_H
#define MODEL_IO_H

#include "nn.h"

/* Saving replaces filename only after the complete new model is written. */
int save_net(const Net *net, const char *filename);
Net *load_net(const char *filename);

/* Callers with tighter limits can require an exact file length and reject
 * unsupported shapes before any network storage is allocated. */
typedef int (*ModelShapeCheck)(const int *layer_sizes, int num_layers);
Net *load_net_checked(const char *filename, ModelShapeCheck accept_shape);

#endif
