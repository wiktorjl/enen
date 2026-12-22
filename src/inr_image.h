#ifndef INR_IMAGE_H
#define INR_IMAGE_H

#include "nn.h"

/* An implicit neural representation stores an image as a function
 * (x, y) -> brightness. The terminal demo and the browser page share it. */
enum {
    INR_SIDE = 32,
    INR_PIXELS = INR_SIDE * INR_SIDE,
    INR_EPOCHS = 3000,
    /* Limits for images and networks the user chooses. */
    INR_MAX_SIDE = 64,
    INR_MAX_PIXELS = INR_MAX_SIDE * INR_MAX_SIDE,
    INR_MAX_FREQUENCIES = 5,
    INR_MAX_HIDDEN = 48,
};

/* The terminal demo's shapes. Each has exactly 59 weights and biases. */
extern int inr_raw_shape[4];
extern int inr_positional_shape[4];

/* Target brightness in [0, 1] on a side x side grid, already rounded to
 * 8-bit grayscale. Every size draws the same heart. */
double inr_heart(int column, int row, int side);

int inr_parameter_count(const Net *net);

/* Two hidden layers, one output, and 2 + 4k inputs for k frequencies. */
int inr_accepts_shape(const int *layer_sizes, int num_layers);

/* Inputs are x, y, then sin and cos of x and y at 2π, 4π, 8π, ... The
 * stored input width tells the decoder how many frequencies to compute.
 *
 * Why add them? Small networks fit slow, smooth changes in x and y most
 * easily. The waves already change quickly across the image, so combining
 * them makes sharp edges and fine detail easier to learn. */
int inr_input_size(int frequencies);

/* Query the network at normalized coordinates x, y in [0, 1]. */
double inr_predict(Net *net, double x, double y);

/* Decompress every pixel of a side x side grid. Returns -1 on a
 * non-finite value. */
int inr_decode(Net *net, double *image, int side);

double inr_mse(const double *image, const double *target,
               const int *indices, int count);

/* Reduce the SGD step from about 0.5 to 0.01 for finer detail. */
double inr_learning_rate(int epoch, int total_epochs);

/* One SGD pass over the first 'samples' pixel indices of 'order'. */
void inr_train_epoch(Net *net, const double *target, int *order, int samples,
                     double learning_rate, int side);

#endif
