#ifndef MODEL_IO_H
#define MODEL_IO_H

#include "nn.h"

/* Saving replaces filename only after the complete new model is written.
 * save_net() stores exact 64-bit doubles. save_net_bits() can store less:
 * 32 writes floats, and 2 to 16 write integers with one scale per weight
 * matrix and bias vector. Loading always returns a double-precision network. */
int save_net(const Net *net, const char *filename);
int save_net_bits(const Net *net, const char *filename, int bits);
int model_valid_bits(int bits);
/* Exact file size for a shape and precision, or -1 if either is invalid. */
long model_file_bytes(const int *layer_sizes, int num_layers, int bits);
Net *load_net(const char *filename);

/* Callers with tighter limits can require an exact file length and reject
 * unsupported shapes before any network storage is allocated. */
typedef int (*ModelShapeCheck)(const int *layer_sizes, int num_layers);
Net *load_net_checked(const char *filename, ModelShapeCheck accept_shape);

#endif
