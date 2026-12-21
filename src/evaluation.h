#ifndef EVALUATION_H
#define EVALUATION_H

#include "nn.h"

typedef struct {
    int correct;
    int total;
    double cross_entropy;
} ClassificationMetrics;

/* Return the first index with the largest value among count > 0 entries. */
int argmax(const double *values, int count);
int predict_class(const double *inputs, Net *net);

/* Mean cross-entropy and correct predictions. If supplied, the confusion
 * matrix uses one row per actual class and one column per predicted class. */
ClassificationMetrics evaluate_classifier(double **inputs, double **targets,
                                            int num_samples, Net *net,
                                            int *confusion_matrix);

#endif
