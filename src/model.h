#ifndef MODEL_H
#define MODEL_H

#include "io/config.h"
#include "nn.h"

/* Create a network with Xavier uniform weights and zero biases. */
Net *create_net(const Config *config);
/* Copy the learned parameters into a network with fresh working memory. */
Net *clone_net(const Net *original);
int net_matches_dimensions(const Net *net, int input_size, int num_classes);
void free_net(Net *net);

#endif
