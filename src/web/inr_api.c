/* Browser facade for the image compression demo. JavaScript drives the
 * schedule and draws pixels; every prediction and update runs in C.
 *
 * Training always uses the full-precision network. Saving writes it at the
 * chosen precision, and the page then shows the network loaded back from
 * that file, which is exactly what someone who downloads it would decode. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WEB_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WEB_EXPORT
#endif

#include "inr_image.h"
#include "io/config.h"
#include "io/model_io.h"
#include "model.h"
#include "training.h"

enum { LIVE = 0, STORED = 1, MAX_EPOCHS = 20000 };

static Net *model;
static Net *stored;
static double target[INR_MAX_PIXELS];
static double images[2][INR_MAX_PIXELS];
static int order[INR_MAX_PIXELS];
static int held_out[INR_MAX_PIXELS];
static int side = INR_SIDE;
static int pixels = INR_PIXELS;
static int samples;
static int epoch;
static int total_epochs = INR_EPOCHS;
static double custom_target[INR_MAX_PIXELS];
static int use_custom_target;

/* Brightness in [0, 1] for one pixel of an image chosen in the browser,
 * in row-major order for the size the next inr_web_start uses. Values are
 * rounded to 8-bit grayscale, like the built-in heart. */
WEB_EXPORT int inr_web_set_custom_pixel(int index, double brightness) {
    if (index < 0 || index >= INR_MAX_PIXELS || !(brightness >= 0.0 && brightness <= 1.0)) {
        return -1;
    }
    custom_target[index] = round(255.0 * brightness) / 255.0;
    return 0;
}

/* Choose what the next inr_web_start compresses: 0 heart, 1 custom image. */
WEB_EXPORT void inr_web_use_custom_image(int custom) {
    use_custom_target = custom != 0;
}

static void discard_stored(void) {
    free_net(stored);
    stored = NULL;
}

WEB_EXPORT void inr_web_cleanup(void) {
    discard_stored();
    free_net(model);
    model = NULL;
    epoch = 0;
}

/* Create fresh weights for a grid_side x grid_side image (32 or 64), with
 * 2 + 4 * frequencies inputs, two hidden layers and one output. hold_out
 * hides 30% of the pixels from training, the same ones for every network
 * shape at that image size. */
WEB_EXPORT int inr_web_start(int grid_side, int frequencies, int hidden1, int hidden2,
                             int hold_out, int epochs) {
    inr_web_cleanup();
    int shape[4] = {inr_input_size(frequencies), hidden1, hidden2, 1};
    if ((grid_side != 32 && grid_side != INR_MAX_SIDE) || frequencies < 0 ||
        !inr_accepts_shape(shape, 4) || epochs < 1 || epochs > MAX_EPOCHS) {
        return -1;
    }
    side = grid_side;
    pixels = side * side;
    Config config = {
        .input_size = shape[0],
        .num_hidden_layers = 2,
        .hidden_layer_sizes = &shape[1],
        .output_size = shape[3],
    };
    srand(42);
    model = create_net(&config);
    if (!model) {
        return -1;
    }
    total_epochs = epochs;
    for (int i = 0; i < pixels; i++) {
        target[i] = use_custom_target ? custom_target[i] : inr_heart(i % side, i / side, side);
        order[i] = i;
        held_out[i] = 0;
    }
    srand(42);
    int held_out_count = hold_out ? (int)lround(0.30 * pixels) : 0;
    samples = pixels - held_out_count;
    if (held_out_count) {
        shuffle_training_order(order, pixels);
        for (int j = samples; j < pixels; j++) {
            held_out[order[j]] = 1;
        }
    }
    return inr_decode(model, images[LIVE], side);
}

/* Train up to 'count' more epochs, then decode. Returns the epoch reached. */
WEB_EXPORT int inr_web_train(int count) {
    if (!model) {
        return -1;
    }
    discard_stored();
    for (int i = 0; i < count && epoch < total_epochs; i++) {
        epoch++;
        inr_train_epoch(model, target, order, samples, inr_learning_rate(epoch, total_epochs),
                        side);
    }
    return inr_decode(model, images[LIVE], side) == 0 ? epoch : -1;
}

/* Write the trained network at 'bits' precision, then load that file into
 * a separate network and decode it. */
WEB_EXPORT int inr_web_save(const char *path, int bits) {
    discard_stored();
    if (!model || save_net_bits(model, path, bits) != 0) {
        return -1;
    }
    stored = load_net_checked(path, inr_accepts_shape);
    if (!stored || inr_decode(stored, images[STORED], side) != 0) {
        discard_stored();
        return -1;
    }
    return 0;
}

WEB_EXPORT int inr_web_side(void) { return side; }
WEB_EXPORT int inr_web_max_side(void) { return INR_MAX_SIDE; }
WEB_EXPORT int inr_web_max_frequencies(void) { return INR_MAX_FREQUENCIES; }
WEB_EXPORT int inr_web_max_hidden(void) { return INR_MAX_HIDDEN; }
WEB_EXPORT int inr_web_total_epochs(void) { return total_epochs; }
WEB_EXPORT int inr_web_epoch(void) { return epoch; }
WEB_EXPORT int inr_web_training_samples(void) { return samples; }
WEB_EXPORT int inr_web_num_layers(void) { return model ? model->num_layers : 0; }
WEB_EXPORT int inr_web_parameters(void) { return model ? inr_parameter_count(model) : 0; }
WEB_EXPORT int inr_web_has_file(void) { return stored != NULL; }

WEB_EXPORT int inr_web_layer_size(int layer) {
    return model && layer >= 0 && layer < model->num_layers ? model->layer_sizes[layer] : 0;
}

/* Exact size of the file inr_web_save would write, or -1. */
WEB_EXPORT int inr_web_file_bytes(int bits) {
    return model ? (int)model_file_bytes(model->layer_sizes, model->num_layers, bits) : -1;
}

static int valid_pixel(int index) {
    return index >= 0 && index < pixels;
}

static int valid_source(int source) {
    return source == LIVE ? model != NULL : source == STORED && stored != NULL;
}

WEB_EXPORT double inr_web_target(int index) { return valid_pixel(index) ? target[index] : NAN; }
WEB_EXPORT int inr_web_is_held_out(int index) { return valid_pixel(index) && held_out[index]; }

/* source 0 is the training network, source 1 the network loaded from the file. */
WEB_EXPORT double inr_web_pixel(int source, int index) {
    return valid_source(source) && valid_pixel(index) ? images[source][index] : NAN;
}

/* Error over every pixel, or only over the held-out keys. */
WEB_EXPORT double inr_web_mse(int source, int held_out_only) {
    if (!valid_source(source)) {
        return NAN;
    }
    if (held_out_only) {
        return samples < pixels
                   ? inr_mse(images[source], target, order + samples, pixels - samples)
                   : NAN;
    }
    static int all[INR_MAX_PIXELS];
    for (int i = 0; i < pixels; i++) {
        all[i] = i;
    }
    return inr_mse(images[source], target, all, pixels);
}

/* Largest per-pixel change that saving at reduced precision caused. */
WEB_EXPORT double inr_web_file_difference(void) {
    if (!stored) {
        return NAN;
    }
    double difference = 0.0;
    for (int i = 0; i < pixels; i++) {
        difference = fmax(difference, fabs(images[STORED][i] - images[LIVE][i]));
    }
    return difference;
}

/* Query between pixel centres to decode at any resolution. */
WEB_EXPORT double inr_web_predict(int source, double x, double y) {
    if (!valid_source(source)) {
        return NAN;
    }
    return inr_predict(source == LIVE ? model : stored, x, y);
}
