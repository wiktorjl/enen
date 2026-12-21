#ifndef REPORT_H
#define REPORT_H

#include "nn.h"

void print_network_shape(const Net *net);
void print_confusion_matrix(const int *matrix, int num_classes);

#endif
