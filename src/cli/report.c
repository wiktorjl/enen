#include <stdio.h>

#include "report.h"

void print_network_shape(const Net *net) {
    if (!net) {
        return;
    }
    printf("Network architecture: ");
    for (int layer = 0; layer < net->num_layers; layer++) {
        printf(layer + 1 == net->num_layers ? "%d\n" : "%d -> ",
               net->layer_sizes[layer]);
    }
}

void print_confusion_matrix(const int *matrix, int num_classes) {
    printf("\nConfusion matrix (rows=actual, columns=predicted):\n     ");
    for (int predicted = 0; predicted < num_classes; predicted++) {
        printf(" %4d", predicted);
    }
    printf("\n");
    for (int actual = 0; actual < num_classes; actual++) {
        printf("%4d ", actual);
        for (int predicted = 0; predicted < num_classes; predicted++) {
            printf(" %4d", matrix[(size_t)actual * (size_t)num_classes +
                                  (size_t)predicted]);
        }
        printf("\n");
    }
}
