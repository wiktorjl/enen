#include <math.h>
#include <string.h>

#include "digit_inference.h"
#include "evaluation.h"

/* Shift the drawing by a fraction of a pixel. Bilinear interpolation blends
 * the four input pixels around each shifted position. */
static void translate_pixels(const double *input, double *output,
                             double offset_x, double offset_y) {
    memset(output, 0, sizeof(*output) * DIGIT_PIXELS);
    for (int row = 0; row < 8; row++) {
        for (int column = 0; column < 8; column++) {
            double source_x = column - offset_x;
            double source_y = row - offset_y;
            int left = (int)floor(source_x);
            int top = (int)floor(source_y);
            double fraction_x = source_x - left;
            double fraction_y = source_y - top;
            double value = 0.0;

            for (int y_step = 0; y_step <= 1; y_step++) {
                int source_row = top + y_step;
                if (source_row < 0 || source_row >= 8) {
                    continue;
                }
                double weight_y = y_step ? fraction_y : 1.0 - fraction_y;
                for (int x_step = 0; x_step <= 1; x_step++) {
                    int source_column = left + x_step;
                    if (source_column < 0 || source_column >= 8) {
                        continue;
                    }
                    double weight_x = x_step ? fraction_x : 1.0 - fraction_x;
                    value += input[source_row * 8 + source_column] *
                             weight_x * weight_y;
                }
            }
            output[row * 8 + column] = value;
        }
    }
}

/* Brighten each pixel slightly toward its brightest direct neighbor, which
 * makes strokes look a little wider. */
static void thicken_pixels(const double *input, double *output) {
    for (int row = 0; row < 8; row++) {
        for (int column = 0; column < 8; column++) {
            int index = row * 8 + column;
            double neighbor = 0.0;
            if (column > 0 && input[index - 1] > neighbor) {
                neighbor = input[index - 1];
            }
            if (column < 7 && input[index + 1] > neighbor) {
                neighbor = input[index + 1];
            }
            if (row > 0 && input[index - 8] > neighbor) {
                neighbor = input[index - 8];
            }
            if (row < 7 && input[index + 8] > neighbor) {
                neighbor = input[index + 8];
            }
            double blended = input[index] * 0.88 + neighbor * 0.12;
            output[index] = input[index] > blended ? input[index] : blended;
            if (output[index] > 1.0) {
                output[index] = 1.0;
            }
        }
    }
}

/* Count each view equally in the final prediction. */
static void add_prediction(const double *pixels, Net *model,
                           double *probabilities, int view_count) {
    forward_pass(pixels, model);
    const double *output = model->activations[model->num_layers - 1];
    for (int digit = 0; digit < DIGIT_CLASSES; digit++) {
        probabilities[digit] += output[digit] / view_count;
    }
}

/* This is test-time augmentation: a small shift or a thicker pen should not
 * change the digit, so averaging over such views gives a steadier answer. */
int predict_drawing(const double *input, Net *model, double *probabilities) {
    const double offsets[][2] = {
        {-0.38, 0.0}, {0.38, 0.0}, {0.0, -0.34}, {0.0, 0.34},
    };
    const int shift_count = (int)(sizeof(offsets) / sizeof(offsets[0]));
    /* Include the original and a thicker drawing alongside the shifted views. */
    const int view_count = shift_count + 2;
    double variant[DIGIT_PIXELS];
    memset(probabilities, 0, sizeof(*probabilities) * DIGIT_CLASSES);

    add_prediction(input, model, probabilities, view_count);
    for (int index = 0; index < shift_count; index++) {
        translate_pixels(input, variant, offsets[index][0], offsets[index][1]);
        add_prediction(variant, model, probabilities, view_count);
    }
    thicken_pixels(input, variant);
    add_prediction(variant, model, probabilities, view_count);
    return argmax(probabilities, DIGIT_CLASSES);
}
