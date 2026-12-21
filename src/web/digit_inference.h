#ifndef DIGIT_INFERENCE_H
#define DIGIT_INFERENCE_H

#include "nn.h"

#define DIGIT_PIXELS 64
#define DIGIT_CLASSES 10

/* Average class probabilities across small variations of an 8x8 drawing. */
int predict_drawing(const double *input, Net *model, double *probabilities);

#endif
