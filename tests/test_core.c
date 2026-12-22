#define _POSIX_C_SOURCE 200809L

#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "evaluation.h"
#include "io/config.h"
#include "io/dataset.h"
#include "io/model_io.h"
#include "model.h"
#include "nn.h"
#include "training.h"

#define CHECK(condition, message) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL: %s\n", message); \
        return EXIT_FAILURE; \
    } \
} while (0)

static int write_text_file(const char *path, const char *contents) {
    FILE *file = fopen(path, "w");
    if (!file) return -1;
    int status = fputs(contents, file) == EOF ? -1 : 0;
    if (fclose(file) != 0) status = -1;
    return status;
}

static int check_rejected_inputs(void) {
    Dataset dataset = {0};
    CHECK(write_text_file("build/invalid_dataset.csv", "0.0,nan,1\n") == 0,
          "invalid dataset fixture is created");
    CHECK(load_dataset("build/invalid_dataset.csv", 2, 3, &dataset) != 0,
          "nonfinite dataset values are rejected");
    CHECK(dataset.inputs == NULL && dataset.targets == NULL,
          "rejected dataset is cleaned up");
    remove("build/invalid_dataset.csv");

    CHECK(write_text_file("build/invalid.conf",
                          "input_size=64\ninput_size=64\n") == 0,
          "invalid config fixture is created");
    Config *config = load_config("build/invalid.conf");
    CHECK(config == NULL, "duplicate config keys are rejected");
    remove("build/invalid.conf");

    int hidden_size = 4;
    Config invalid = {
        .input_size = 3,
        .output_size = 3,
        .num_hidden_layers = INT_MAX,
        .hidden_layer_sizes = &hidden_size,
    };
    CHECK(create_net(&invalid) == NULL,
          "invalid layer counts are rejected before addition or allocation");

    CHECK(write_text_file("build/truncated.model", "ENEN") == 0,
          "truncated model fixture is created");
    Net *net = load_net("build/truncated.model");
    CHECK(net == NULL, "truncated models are rejected");
    remove("build/truncated.model");
    return EXIT_SUCCESS;
}

static int check_dataset(const Dataset *dataset, int expected_samples) {
    int class_counts[10] = {0};
    CHECK(dataset->num_samples == expected_samples,
          "dataset has the expected sample count");
    CHECK(dataset->input_size == 64, "dataset has 64 input features");
    CHECK(dataset->num_classes == 10, "dataset has 10 classes");

    for (int sample = 0; sample < dataset->num_samples; sample++) {
        double target_sum = 0.0;
        int label = -1;
        for (int feature = 0; feature < dataset->input_size; feature++) {
            CHECK(dataset->inputs[sample][feature] >= 0.0 &&
                  dataset->inputs[sample][feature] <= 1.0,
                  "features are normalized");
        }
        for (int class_id = 0; class_id < dataset->num_classes; class_id++) {
            double target = dataset->targets[sample][class_id];
            CHECK(target == 0.0 || target == 1.0, "targets are one-hot values");
            if (target == 1.0) label = class_id;
            target_sum += target;
        }
        CHECK(target_sum == 1.0, "each target has exactly one class");
        class_counts[label]++;
    }
    for (int class_id = 0; class_id < dataset->num_classes; class_id++) {
        CHECK(class_counts[class_id] > 0, "every digit class is represented");
    }
    return EXIT_SUCCESS;
}

static int check_failed_model_save(Net *net, const char *path) {
    /* Restrict only the child: this deterministically simulates a late write
     * failure without filling a disk or changing the parent's resource limits. */
    pid_t child = fork();
    CHECK(child >= 0, "checkpoint failure child is created");
    if (child == 0) {
        struct rlimit limit;
        if (signal(SIGXFSZ, SIG_IGN) == SIG_ERR ||
            getrlimit(RLIMIT_FSIZE, &limit) != 0) {
            _exit(2);
        }
        limit.rlim_cur = 32;
        if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
            _exit(2);
        }
        _exit(save_net(net, path) == -1 ? 0 : 1);
    }
    int status;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0,
          "the simulated checkpoint write fails cleanly");
    Net *preserved = load_net(path);
    CHECK(preserved != NULL, "the previous checkpoint survives a failed save");
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        size_t weights_bytes = sizeof(double) * (size_t)net->layer_sizes[layer] *
                               (size_t)net->layer_sizes[layer + 1];
        size_t biases_bytes = sizeof(double) *
                              (size_t)net->layer_sizes[layer + 1];
        CHECK(memcmp(net->weights[layer], preserved->weights[layer],
                     weights_bytes) == 0 &&
                  memcmp(net->biases[layer], preserved->biases[layer],
                         biases_bytes) == 0,
              "the previous checkpoint retains every parameter exactly");
    }
    free_net(preserved);
    return EXIT_SUCCESS;
}

static long read_file(const char *path, unsigned char *bytes, long capacity) {
    FILE *file = fopen(path, "rb");
    if (!file) return -1;
    long length = (long)fread(bytes, 1, (size_t)capacity, file);
    int extra = fgetc(file);
    fclose(file);
    return extra == EOF ? length : -1;
}

static int write_file(const char *path, const unsigned char *bytes, long length) {
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    int status = fwrite(bytes, 1, (size_t)length, file) == (size_t)length ? 0 : -1;
    if (fclose(file) != 0) status = -1;
    return status;
}

static int accept_any_shape(const int *layer_sizes, int num_layers) {
    (void)layer_sizes;
    return num_layers > 0;
}

/* Every stored parameter must be within half a quantization step. */
static int within_step(const double *original, const double *loaded, int count, int bits) {
    double largest = 0.0;
    for (int i = 0; i < count; i++) largest = fmax(largest, fabs(original[i]));
    for (int i = 0; i < count; i++) {
        double tolerance = bits == 32 ? fabs(original[i]) * 1e-7
                                      : largest / ((1 << (bits - 1)) - 1) * 0.5000001;
        if (fabs(original[i] - loaded[i]) > tolerance) return 0;
    }
    return 1;
}

static int check_model_precision(void) {
    int hidden[] = {5, 4};
    Config config = {.input_size = 3, .num_hidden_layers = 2,
                     .hidden_layer_sizes = hidden, .output_size = 2};
    srand(7);
    Net *net = create_net(&config);
    CHECK(net != NULL, "precision test network is created");
    /* Give one bias vector values; the others stay zero (scale zero). */
    net->biases[1][0] = 0.75;
    net->biases[1][3] = -0.3;
    const char *path = "build/precision.model";
    const char *exact = "build/exact.model";
    static unsigned char bytes[4096], reference[4096];

    CHECK(save_net(net, exact) == 0 && save_net_bits(net, path, 64) == 0,
          "64-bit saves succeed");
    long exact_length = read_file(exact, reference, sizeof(reference));
    CHECK(exact_length > 0 && exact_length == read_file(path, bytes, sizeof(bytes)) &&
          memcmp(bytes, reference, (size_t)exact_length) == 0,
          "64-bit precision writes the original exact format byte for byte");
    CHECK(exact_length == model_file_bytes(net->layer_sizes, net->num_layers, 64),
          "64-bit size formula matches the file");

    const int widths[] = {32, 16, 12, 8, 6, 4, 3, 2};
    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); w++) {
        int bits = widths[w];
        CHECK(save_net_bits(net, path, bits) == 0, "reduced precision save succeeds");
        long length = read_file(path, bytes, sizeof(bytes));
        CHECK(length == model_file_bytes(net->layer_sizes, net->num_layers, bits),
              "reduced precision size formula matches the file");
        CHECK(length < exact_length, "reduced precision files are smaller");
        Net *loaded = load_net_checked(path, accept_any_shape);
        CHECK(loaded != NULL && net_matches_dimensions(loaded, 3, 2),
              "reduced precision model loads with its shape");
        for (int layer = 0; layer < net->num_layers - 1; layer++) {
            int weights = net->layer_sizes[layer] * net->layer_sizes[layer + 1];
            CHECK(within_step(net->weights[layer], loaded->weights[layer], weights, bits),
                  "weights round trip within half a step");
            CHECK(within_step(net->biases[layer], loaded->biases[layer],
                              net->layer_sizes[layer + 1], bits),
                  "biases round trip within half a step");
        }
        CHECK(loaded->biases[0][0] == 0.0 && loaded->biases[2][0] == 0.0,
              "all-zero tensors stay exactly zero");
        free_net(loaded);
    }

    CHECK(save_net_bits(net, path, 1) == -1 && save_net_bits(net, path, 17) == -1 &&
          save_net_bits(net, path, 0) == -1 && save_net_bits(net, path, 48) == -1,
          "unsupported precisions are refused");
    CHECK(!model_valid_bits(33) && model_valid_bits(2) && model_valid_bits(16),
          "precision validation matches the format");

    /* 3-bit: 54 parameters use 162 bits, so the final byte has padding. */
    CHECK(save_net_bits(net, path, 3) == 0, "3-bit save succeeds");
    long length = read_file(path, bytes, sizeof(bytes));
    CHECK(length > 0, "3-bit file is readable");
    long bits_field = 12 + 4L * net->num_layers;
    unsigned char tampered[4096];
    memcpy(tampered, bytes, (size_t)length);
    tampered[length - 1] |= 0x80;
    CHECK(write_file(path, tampered, length) == 0 && load_net(path) == NULL,
          "nonzero padding bits are rejected");
    memcpy(tampered, bytes, (size_t)length);
    tampered[bits_field] = 64;
    CHECK(write_file(path, tampered, length) == 0 && load_net(path) == NULL,
          "version 2 files cannot claim 64-bit precision");
    tampered[bits_field] = 17;
    CHECK(write_file(path, tampered, length) == 0 && load_net(path) == NULL,
          "unsupported stored precision is rejected");
    CHECK(write_file(path, bytes, length - 1) == 0 && load_net(path) == NULL &&
          load_net_checked(path, accept_any_shape) == NULL,
          "truncated reduced precision files are rejected");
    memcpy(tampered, bytes, (size_t)length);
    tampered[length] = 0;
    CHECK(write_file(path, tampered, length + 1) == 0 && load_net(path) == NULL &&
          load_net_checked(path, accept_any_shape) == NULL,
          "trailing bytes after a reduced precision payload are rejected");
    float negative = -1.0f;
    memcpy(tampered, bytes, (size_t)length);
    memcpy(tampered + bits_field + 4, &negative, sizeof(negative));
    CHECK(write_file(path, tampered, length) == 0 && load_net(path) == NULL,
          "negative scales are rejected");

    remove(path);
    remove(exact);
    free_net(net);
    return EXIT_SUCCESS;
}

static int check_network(void) {
    const double tied_scores[] = {0.2, 0.4, 0.4};
    CHECK(argmax(tied_scores, 3) == 1, "ties select the first highest score");

    int hidden_size = 6;
    Config config = {
        .input_size = 2,
        .output_size = 3,
        .num_hidden_layers = 1,
        .hidden_layer_sizes = &hidden_size,
        .learning_rate = 0.1,
        .epochs = 500
    };
    double input_rows[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
    double target_rows[3][3] = {{1.0, 0.0, 0.0},
                                {0.0, 1.0, 0.0},
                                {0.0, 0.0, 1.0}};
    double *inputs[3] = {input_rows[0], input_rows[1], input_rows[2]};
    double *targets[3] = {target_rows[0], target_rows[1], target_rows[2]};

    srand(7);
    Net *net = create_net(&config);
    CHECK(net != NULL, "network creation succeeds");
    forward_pass(inputs[0], net);
    double probability_sum = 0.0;
    for (int class_id = 0; class_id < 3; class_id++) {
        CHECK(net->activations[2][class_id] > 0.0 &&
              net->activations[2][class_id] < 1.0,
              "softmax outputs are probabilities");
        probability_sum += net->activations[2][class_id];
    }
    CHECK(fabs(probability_sum - 1.0) < 1e-12,
          "softmax probabilities sum to one");

    ClassificationMetrics before = evaluate_classifier(inputs, targets, 3,
                                                         net, NULL);
    CHECK(train_classifier(inputs, targets, 3, net, config.epochs,
                           config.learning_rate) == 0,
          "training succeeds");
    int confusion[9];
    ClassificationMetrics after = evaluate_classifier(inputs, targets, 3,
                                                       net, confusion);
    CHECK(after.cross_entropy < before.cross_entropy,
          "training lowers cross-entropy");
    CHECK(after.correct == 3, "trained network classifies the toy set");
    const int expected[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    CHECK(memcmp(confusion, expected, sizeof(expected)) == 0,
          "each class has one correct prediction in the confusion matrix");

    CHECK(save_net(net, "build/test.model") == 0, "model save succeeds");
    CHECK(check_failed_model_save(net, "build/test.model") == EXIT_SUCCESS,
          "checkpoint replacement preserves the previous model on failure");
    Net *loaded = load_net("build/test.model");
    CHECK(loaded != NULL, "model load succeeds");
    CHECK(net_matches_dimensions(loaded, 2, 3),
          "loaded model retains its dimensions");
    for (int sample = 0; sample < 3; sample++) {
        CHECK(predict_class(inputs[sample], net) ==
              predict_class(inputs[sample], loaded),
              "loaded model retains its predictions");
    }

    Net *clone = clone_net(net);
    CHECK(clone != NULL, "network clone succeeds");
    CHECK(predict_class(inputs[1], clone) == predict_class(inputs[1], net),
          "network clone retains predictions");

    remove("build/test.model");
    free_net(clone);
    free_net(loaded);
    free_net(net);
    return EXIT_SUCCESS;
}

int main(void) {
    Config *config = load_config("conf/digits.conf");
    CHECK(config != NULL, "project configuration loads");
    CHECK(config->input_size == 64, "configuration uses 64 pixels");
    CHECK(config->output_size == 10, "configuration uses ten digit classes");

    Dataset training = {0};
    Dataset test = {0};
    CHECK(load_dataset(config->train_dataset_path, config->input_size,
                       config->output_size, &training) == 0,
          "training dataset loads");
    CHECK(load_dataset(config->test_dataset_path, config->input_size,
                       config->output_size, &test) == 0,
          "test dataset loads");
    CHECK(check_dataset(&training, 3823) == EXIT_SUCCESS,
          "training dataset is valid");
    CHECK(check_dataset(&test, 1797) == EXIT_SUCCESS,
          "test dataset is valid");
    CHECK(load_optdigits_dataset("datasets/optdigits.tes", &test) == 0,
          "loading into an initialized dataset safely replaces its contents");
    CHECK(check_dataset(&test, 1797) == EXIT_SUCCESS,
          "replacement dataset remains valid");
    CHECK(check_network() == EXIT_SUCCESS, "network behavior is valid");
    CHECK(check_model_precision() == EXIT_SUCCESS,
          "reduced precision model files are valid");
    CHECK(check_rejected_inputs() == EXIT_SUCCESS,
          "malformed inputs are rejected safely");

    free_dataset(&training);
    free_dataset(&test);
    free_config(config);
    printf("All core tests passed.\n");
    return EXIT_SUCCESS;
}
