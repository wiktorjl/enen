#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "atomic_file.h"
#include "model.h"
#include "model_internal.h"
#include "model_io.h"

#define MODEL_MAGIC UINT32_C(0x4E454E45)
#define MODEL_VERSION UINT32_C(1)

/*
 * Files contain, in order and without padding:
 *
 *   uint32 magic, uint32 version, uint32 number_of_layers
 *   int32 layer_size[number_of_layers]
 *   double weights for each adjacent layer pair (source-major matrix order)
 *   double biases for each adjacent layer pair
 *
 * The fixed-width integer fields make their sizes explicit. Doubles and all
 * multi-byte values are written in the host's byte order, so load_net() expects
 * the same binary representation that save_net() wrote. The magic and version
 * reject unrelated or future formats before any large allocation is attempted.
 */

static int write_items(FILE *file, const void *items, size_t item_size,
                       size_t item_count) {
    return fwrite(items, item_size, item_count, file) == item_count ? 0 : -1;
}

static int finite_parameters(const Net *net) {
    /* NaN or infinity would poison every later prediction, so reject either. */
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        size_t weight_count = (size_t)net->layer_sizes[layer] *
                              (size_t)net->layer_sizes[layer + 1];
        for (size_t index = 0; index < weight_count; index++) {
            if (!isfinite(net->weights[layer][index])) {
                return 0;
            }
        }
        for (int index = 0; index < net->layer_sizes[layer + 1]; index++) {
            if (!isfinite(net->biases[layer][index])) {
                return 0;
            }
        }
    }
    return 1;
}

int save_net(const Net *net, const char *filename) {
    if (!net || !filename || !finite_parameters(net)) {
        fprintf(stderr, "Cannot save a model with invalid parameters\n");
        return -1;
    }
    AtomicFile output;
    if (open_atomic_file(&output, filename) != 0) {
        fprintf(stderr, "Failed to open model '%s' for writing: ", filename);
        perror(NULL);
        return -1;
    }
    FILE *file = output.stream;

    /* Header and architecture come first so a reader can size the network. */
    uint32_t magic = MODEL_MAGIC;
    uint32_t version = MODEL_VERSION;
    uint32_t num_layers = (uint32_t)net->num_layers;
    int status = 0;
    if (write_items(file, &magic, sizeof(magic), 1) != 0 ||
        write_items(file, &version, sizeof(version), 1) != 0 ||
        write_items(file, &num_layers, sizeof(num_layers), 1) != 0) {
        status = -1;
    }
    for (int layer = 0; status == 0 && layer < net->num_layers; layer++) {
        int32_t size = (int32_t)net->layer_sizes[layer];
        status = write_items(file, &size, sizeof(size), 1);
    }
    /* Parameters are grouped as all weight matrices, then all bias vectors. */
    for (int layer = 0; status == 0 && layer < net->num_layers - 1; layer++) {
        size_t count = (size_t)net->layer_sizes[layer] *
                       (size_t)net->layer_sizes[layer + 1];
        status = write_items(file, net->weights[layer], sizeof(double), count);
    }
    for (int layer = 0; status == 0 && layer < net->num_layers - 1; layer++) {
        size_t count = (size_t)net->layer_sizes[layer + 1];
        status = write_items(file, net->biases[layer], sizeof(double), count);
    }
    if (status == 0) {
        status = commit_atomic_file(&output);
    } else {
        discard_atomic_file(&output);
    }
    if (status != 0) {
        fprintf(stderr, "Failed while writing model '%s'\n", filename);
    }
    return status;
}

/* The header has already bounded every size. Even the largest allowed
 * network fits in a 64-bit byte count on both native and Wasm builds. */
static int has_expected_payload(FILE *file, const int *sizes, int num_layers) {
    uint64_t parameters = 0;
    for (int layer = 0; layer < num_layers - 1; layer++) {
        /* Each destination has one weight per source and one bias. */
        parameters += ((uint64_t)sizes[layer] + 1) * (uint64_t)sizes[layer + 1];
    }

    long start = ftell(file);
    if (start < 0 || fseek(file, 0, SEEK_END) != 0) {
        return 0;
    }
    long end = ftell(file);
    if (end < start || (uint64_t)(end - start) != parameters * sizeof(double)) {
        return 0;
    }
    return fseek(file, start, SEEK_SET) == 0;
}

Net *load_net(const char *filename) {
    return load_net_checked(filename, NULL);
}

Net *load_net_checked(const char *filename, ModelShapeCheck accept_shape) {
    if (!filename) {
        return NULL;
    }
    FILE *file = fopen(filename, "rb");
    if (!file) {
        fprintf(stderr, "Failed to open model '%s' for reading: ", filename);
        perror(NULL);
        return NULL;
    }

    /* Validate the small fixed header before trusting any stored dimensions. */
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t stored_layers = 0;
    if (fread(&magic, sizeof(magic), 1, file) != 1 || magic != MODEL_MAGIC ||
        fread(&version, sizeof(version), 1, file) != 1 ||
        version != MODEL_VERSION ||
        fread(&stored_layers, sizeof(stored_layers), 1, file) != 1 ||
        stored_layers < 2 || stored_layers > MAX_MODEL_LAYERS) {
        fprintf(stderr, "Invalid or unsupported model '%s'\n", filename);
        fclose(file);
        return NULL;
    }

    int num_layers = (int)stored_layers;
    int layer_sizes[MAX_MODEL_LAYERS];
    int status = 0;
    for (int layer = 0; layer < num_layers; layer++) {
        int32_t size = 0;
        if (fread(&size, sizeof(size), 1, file) != 1 || size <= 0 ||
            size > MAX_LAYER_SIZE) {
            status = -1;
            break;
        }
        layer_sizes[layer] = (int)size;
    }

    /* Check the shape and payload on the same open file we will load. */
    if (status == 0 && accept_shape &&
        (!accept_shape(layer_sizes, num_layers) ||
         !has_expected_payload(file, layer_sizes, num_layers))) {
        fclose(file);
        return NULL;
    }

    Net *net = NULL;
    if (status == 0) {
        net = allocate_net(layer_sizes, num_layers);
        if (!net) {
            status = -1;
        }
    }

    for (int layer = 0; status == 0 && layer < num_layers - 1; layer++) {
        size_t count = (size_t)net->layer_sizes[layer] *
                       (size_t)net->layer_sizes[layer + 1];
        if (fread(net->weights[layer], sizeof(double), count, file) != count) {
            status = -1;
        }
    }
    for (int layer = 0; status == 0 && layer < num_layers - 1; layer++) {
        size_t count = (size_t)net->layer_sizes[layer + 1];
        if (fread(net->biases[layer], sizeof(double), count, file) != count) {
            status = -1;
        }
    }
    /* Reject non-finite parameters and any trailing bytes after the payload. */
    if (status == 0 && !finite_parameters(net)) {
        status = -1;
    }
    if (status == 0 && fgetc(file) != EOF) {
        status = -1;
    }
    if (ferror(file)) {
        status = -1;
    }
    if (fclose(file) != 0) {
        status = -1;
    }
    if (status != 0) {
        fprintf(stderr, "Model '%s' is truncated or malformed\n", filename);
        free_net(net);
        return NULL;
    }
    return net;
}
