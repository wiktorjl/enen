#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WEB_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WEB_EXPORT
#endif

#include "digit_inference.h"
#include "evaluation.h"
#include "io/config.h"
#include "io/dataset.h"
#include "io/model_io.h"
#include "model.h"
#include "nn.h"
#include "training.h"
#include "web_api.h"

#define MIN_HIDDEN_SIZE 4
#define MAX_HIDDEN_SIZE 256
#define WEB_MODEL_LAYER_COUNT 4

static Dataset training_data;
static Dataset test_data;
static Dataset synthetic_data;
static Net *model;
static double input_buffer[DIGIT_PIXELS];
static double prediction_probabilities[DIGIT_CLASSES];
static ClassificationMetrics latest_metrics;
static int completed_epochs;
static int configured_hidden_sizes[] = {128, 64};
static int *training_order;
static int training_order_count;
static int training_order_position;
/* Set from an epoch's shuffle until its last example. Saving the model or
 * changing the training data must wait for the epoch to end. */
static int epoch_in_progress;
static double *activation_snapshot;
static int activation_snapshot_count;
static int last_training_label = -1;
static unsigned int activation_version;

/* Model setup and session state */

static void clear_training_progress(void) {
    free(training_order);
    training_order = NULL;
    training_order_count = 0;
    training_order_position = 0;
    epoch_in_progress = 0;
    free(activation_snapshot);
    activation_snapshot = NULL;
    activation_snapshot_count = 0;
    last_training_label = -1;
    activation_version = 0;
    completed_epochs = 0;
}

static int model_activation_count(const Net *candidate) {
    int count = 0;
    for (int layer = 0; layer < candidate->num_layers; layer++) {
        count += candidate->layer_sizes[layer];
    }
    return count;
}

/* A freshly initialized model and a loaded model start a new session
 * in exactly the same way. Keep the current model until its replacement
 * and its activation snapshot are both ready. */
static int install_model(Net *candidate) {
    if (!candidate) {
        return -1;
    }
    int snapshot_count = model_activation_count(candidate);
    double *candidate_snapshot = calloc((size_t)snapshot_count,
                                        sizeof(*candidate_snapshot));
    if (!candidate_snapshot) {
        free_net(candidate);
        return -1;
    }

    free_net(model);
    model = candidate;
    clear_training_progress();
    activation_snapshot = candidate_snapshot;
    activation_snapshot_count = snapshot_count;
    configured_hidden_sizes[0] = model->layer_sizes[1];
    configured_hidden_sizes[1] = model->layer_sizes[2];
    memset(input_buffer, 0, sizeof(input_buffer));
    memset(prediction_probabilities, 0, sizeof(prediction_probabilities));
    memset(&latest_metrics, 0, sizeof(latest_metrics));
    return 0;
}

WEB_EXPORT int web_initialize(const char *training_path,
                              const char *test_path) {
    if (!training_path || !test_path) {
        return -1;
    }
    web_cleanup();
    if (load_optdigits_dataset(training_path, &training_data) != 0) {
        web_cleanup();
        return -1;
    }
    if (load_optdigits_dataset(test_path, &test_data) != 0) {
        web_cleanup();
        return -1;
    }
    if (web_reset_model(0x454e454eU) != 0) {
        web_cleanup();
        return -1;
    }
    return 0;
}

WEB_EXPORT void web_cleanup(void) {
    free_net(model);
    model = NULL;
    clear_training_progress();
    free_dataset(&training_data);
    free_dataset(&test_data);
    free_dataset(&synthetic_data);
    memset(input_buffer, 0, sizeof(input_buffer));
    memset(prediction_probabilities, 0, sizeof(prediction_probabilities));
    memset(&latest_metrics, 0, sizeof(latest_metrics));
}

WEB_EXPORT int web_reset_model(unsigned int seed) {
    return web_configure_model(configured_hidden_sizes[0],
                               configured_hidden_sizes[1], seed);
}

static int valid_hidden_size(int size) {
    return size >= MIN_HIDDEN_SIZE && size <= MAX_HIDDEN_SIZE;
}

WEB_EXPORT int web_configure_model(int first_hidden_size,
                                   int second_hidden_size,
                                   unsigned int seed) {
    if (!valid_hidden_size(first_hidden_size) ||
        !valid_hidden_size(second_hidden_size)) {
        return -1;
    }
    int hidden_sizes[] = {first_hidden_size, second_hidden_size};
    Config config = {
        .input_size = DIGIT_PIXELS,
        .output_size = DIGIT_CLASSES,
        .num_hidden_layers = 2,
        .hidden_layer_sizes = hidden_sizes,
    };
    srand(seed);
    return install_model(create_net(&config));
}

/* Training can pause between examples within a shuffled epoch. */

static double *combined_training_input(int sample_index) {
    if (sample_index < training_data.num_samples) {
        return training_data.inputs[sample_index];
    }
    return synthetic_data.inputs[sample_index - training_data.num_samples];
}

static double *combined_training_target(int sample_index) {
    if (sample_index < training_data.num_samples) {
        return training_data.targets[sample_index];
    }
    return synthetic_data.targets[sample_index - training_data.num_samples];
}

static int prepare_training_order(void) {
    if (epoch_in_progress) {
        return 0;
    }
    int total_samples = training_data.num_samples + synthetic_data.num_samples;
    if (total_samples <= 0) {
        return -1;
    }
    if (training_order_count != total_samples) {
        int *replacement = realloc(training_order,
                                   sizeof(*replacement) *
                                       (size_t)total_samples);
        if (!replacement) {
            return -1;
        }
        training_order = replacement;
        training_order_count = total_samples;
    }
    for (int sample = 0; sample < total_samples; sample++) {
        training_order[sample] = sample;
    }
    shuffle_training_order(training_order, total_samples);
    training_order_position = 0;
    epoch_in_progress = 1;
    return 0;
}

static void capture_activations(void) {
    int offset = 0;
    for (int layer = 0; layer < model->num_layers; layer++) {
        int size = model->layer_sizes[layer];
        memcpy(activation_snapshot + offset, model->activations[layer],
               sizeof(*activation_snapshot) * (size_t)size);
        offset += size;
    }
    activation_version++;
}

WEB_EXPORT int web_train_batch(int max_samples, double learning_rate) {
    if (!model || !training_data.inputs || !isfinite(learning_rate) ||
        learning_rate <= 0.0 || max_samples <= 0 ||
        prepare_training_order() != 0) {
        return -1;
    }

    int remaining = training_order_count - training_order_position;
    int processed = max_samples < remaining ? max_samples : remaining;
    double *last_input = NULL;
    double *last_target = NULL;
    for (int count = 0; count < processed; count++) {
        int sample = training_order[training_order_position++];
        last_input = combined_training_input(sample);
        last_target = combined_training_target(sample);
        forward_pass(last_input, model);
        backward_pass(last_target, model, learning_rate);
    }

    /* Show the updated model responding to the actual last trained sample. */
    forward_pass(last_input, model);
    memcpy(input_buffer, last_input, sizeof(input_buffer));
    last_training_label = argmax(last_target, DIGIT_CLASSES);
    capture_activations();
    memset(prediction_probabilities, 0, sizeof(prediction_probabilities));
    memset(&latest_metrics, 0, sizeof(latest_metrics));

    if (training_order_position == training_order_count) {
        completed_epochs++;
        training_order_position = 0;
        epoch_in_progress = 0;
    }
    return processed;
}

WEB_EXPORT int web_train_epoch(double learning_rate) {
    int starting_epoch = completed_epochs;
    int total_samples = training_data.num_samples + synthetic_data.num_samples;
    do {
        if (web_train_batch(total_samples, learning_rate) <= 0) {
            return -1;
        }
    } while (completed_epochs == starting_epoch);
    return 0;
}

WEB_EXPORT int web_epochs_trained(void) {
    return completed_epochs;
}

WEB_EXPORT int web_epoch_position(void) {
    return epoch_in_progress ? training_order_position : 0;
}

/* Held-out evaluation */

WEB_EXPORT int web_evaluate(void) {
    if (!model || !test_data.inputs) {
        return -1;
    }
    latest_metrics = evaluate_classifier(test_data.inputs, test_data.targets,
                                         test_data.num_samples, model, NULL);
    return 0;
}

WEB_EXPORT double web_accuracy(void) {
    if (latest_metrics.total <= 0) {
        return 0.0;
    }
    return (double)latest_metrics.correct / latest_metrics.total;
}

WEB_EXPORT double web_loss(void) {
    return latest_metrics.cross_entropy;
}

/* Network visualization */

WEB_EXPORT int web_num_layers(void) {
    return model ? model->num_layers : 0;
}

WEB_EXPORT int web_layer_size(int layer) {
    if (!model || layer < 0 || layer >= model->num_layers) {
        return 0;
    }
    return model->layer_sizes[layer];
}

WEB_EXPORT double web_activation(int layer, int node) {
    if (!model || layer < 0 || layer >= model->num_layers || node < 0 ||
        node >= model->layer_sizes[layer]) {
        return 0.0;
    }
    return model->activations[layer][node];
}

WEB_EXPORT double *web_layer_weights(int layer) {
    if (!model || layer < 0 || layer >= model->num_layers - 1) {
        return NULL;
    }
    return model->weights[layer];
}

WEB_EXPORT double *web_activation_snapshot(void) {
    return activation_snapshot;
}

WEB_EXPORT int web_activation_count(void) {
    return activation_snapshot_count;
}

WEB_EXPORT int web_last_training_label(void) {
    return last_training_label;
}

WEB_EXPORT unsigned int web_activation_version(void) {
    return activation_version;
}

/* Direct inspection and drawing recognition */

WEB_EXPORT double *web_input_buffer(void) {
    return input_buffer;
}

static int valid_input(void) {
    for (int pixel = 0; pixel < DIGIT_PIXELS; pixel++) {
        double value = input_buffer[pixel];
        if (!isfinite(value) || value < 0.0 || value > 1.0) {
            return 0;
        }
    }
    return 1;
}

WEB_EXPORT int web_inspect_input(void) {
    if (!model || !valid_input()) {
        return -1;
    }
    return predict_class(input_buffer, model);
}

WEB_EXPORT int web_predict(void) {
    if (!model || !valid_input()) {
        return -1;
    }
    return predict_drawing(input_buffer, model, prediction_probabilities);
}

WEB_EXPORT double web_probability(int digit) {
    if (digit < 0 || digit >= DIGIT_CLASSES) {
        return 0.0;
    }
    return prediction_probabilities[digit];
}

/* Official and synthetic samples */

WEB_EXPORT int web_training_samples(void) {
    return training_data.num_samples;
}

WEB_EXPORT int web_test_samples(void) {
    return test_data.num_samples;
}

WEB_EXPORT int web_synthetic_samples(void) {
    return synthetic_data.num_samples;
}

WEB_EXPORT int web_clear_synthetic_samples(void) {
    if (epoch_in_progress) {
        return -1;
    }
    free_dataset(&synthetic_data);
    return 0;
}

WEB_EXPORT int web_add_synthetic_sample(int label) {
    if (epoch_in_progress || label < 0 || label >= DIGIT_CLASSES ||
        !valid_input()) {
        return -1;
    }

    int old_count = synthetic_data.num_samples;
    double **new_inputs = realloc(
        synthetic_data.inputs,
        sizeof(*synthetic_data.inputs) * (size_t)(old_count + 1));
    if (!new_inputs) {
        return -1;
    }
    synthetic_data.inputs = new_inputs;
    double **new_targets = realloc(
        synthetic_data.targets,
        sizeof(*synthetic_data.targets) * (size_t)(old_count + 1));
    if (!new_targets) {
        return -1;
    }
    synthetic_data.targets = new_targets;

    double *input = malloc(sizeof(*input) * DIGIT_PIXELS);
    double *target = calloc(DIGIT_CLASSES, sizeof(*target));
    if (!input || !target) {
        free(input);
        free(target);
        return -1;
    }
    memcpy(input, input_buffer, sizeof(*input) * DIGIT_PIXELS);
    target[label] = 1.0;
    synthetic_data.inputs[old_count] = input;
    synthetic_data.targets[old_count] = target;
    synthetic_data.num_samples++;
    synthetic_data.input_size = DIGIT_PIXELS;
    synthetic_data.num_classes = DIGIT_CLASSES;
    return 0;
}

WEB_EXPORT int web_copy_test_sample(int sample_index) {
    if (sample_index < 0 || sample_index >= test_data.num_samples) {
        return -1;
    }
    memcpy(input_buffer, test_data.inputs[sample_index], sizeof(input_buffer));
    return argmax(test_data.targets[sample_index], DIGIT_CLASSES);
}

WEB_EXPORT int web_copy_training_sample(int sample_index) {
    int total_samples = training_data.num_samples + synthetic_data.num_samples;
    if (sample_index < 0 || sample_index >= total_samples) {
        return -1;
    }
    memcpy(input_buffer, combined_training_input(sample_index),
           sizeof(input_buffer));
    return argmax(combined_training_target(sample_index), DIGIT_CLASSES);
}

WEB_EXPORT int web_test_label(int sample_index) {
    if (sample_index < 0 || sample_index >= test_data.num_samples) {
        return -1;
    }
    return argmax(test_data.targets[sample_index], DIGIT_CLASSES);
}

/* Saved models */

static int valid_web_shape(const int *sizes, int num_layers) {
    return num_layers == WEB_MODEL_LAYER_COUNT && sizes[0] == DIGIT_PIXELS &&
           valid_hidden_size(sizes[1]) && valid_hidden_size(sizes[2]) &&
           sizes[3] == DIGIT_CLASSES;
}

WEB_EXPORT int web_save_model(const char *path) {
    if (!path || !model || !valid_web_shape(model->layer_sizes, model->num_layers) ||
        epoch_in_progress || training_order_position != 0) {
        return -1;
    }
    return save_net(model, path);
}

WEB_EXPORT int web_load_model(const char *path) {
    return install_model(load_net_checked(path, valid_web_shape));
}
