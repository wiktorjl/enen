#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "atomic_file.h"
#include "model.h"
#include "model_internal.h"
#include "model_io.h"

#define MODEL_MAGIC UINT32_C(0x4E454E45)
#define MODEL_VERSION_EXACT UINT32_C(1)
#define MODEL_VERSION_REDUCED UINT32_C(2)

/*
 * Version 1 files (64-bit, exact) contain, in order and without padding:
 *
 *   uint32 magic, uint32 version, uint32 number_of_layers
 *   int32 layer_size[number_of_layers]
 *   double weights for each adjacent layer pair (source-major matrix order)
 *   double biases for each adjacent layer pair
 *
 * Version 2 files store the same parameters, in the same order, with less
 * precision. After the layer sizes comes uint32 bits, then either
 *
 *   bits == 32:      one float per parameter, or
 *   bits 2 to 16:    one float scale per weight matrix (in layer order), then
 *                    one per bias vector, followed by every parameter as a
 *                    signed integer of 'bits' bits, packed least significant
 *                    bit first. Zero bits pad the final byte. A stored
 *                    integer q means q * scale.
 *
 * Training always uses doubles. Precision only decides what is written.
 *
 * The fixed-width integer fields make their sizes explicit. Floating-point and
 * multi-byte integer values are written in the host's byte order, so load_net()
 * expects the same binary representation that save_net() wrote. The magic and
 * version reject unrelated or future formats before any large allocation.
 */

int model_valid_bits(int bits) {
    return bits == 64 || bits == 32 || (bits >= 2 && bits <= 16);
}

static uint64_t parameter_count(const int *sizes, int num_layers) {
    uint64_t parameters = 0;
    for (int layer = 0; layer < num_layers - 1; layer++) {
        /* Each destination has one weight per source and one bias. */
        parameters += ((uint64_t)sizes[layer] + 1) * (uint64_t)sizes[layer + 1];
    }
    return parameters;
}

/* Bytes after the layer sizes (and after the bits field in version 2). */
static uint64_t payload_bytes(const int *sizes, int num_layers, int bits) {
    uint64_t parameters = parameter_count(sizes, num_layers);
    if (bits == 64) {
        return parameters * sizeof(double);
    }
    if (bits == 32) {
        return parameters * sizeof(float);
    }
    uint64_t scales = 2 * (uint64_t)(num_layers - 1) * sizeof(float);
    return scales + (parameters * (uint64_t)bits + 7) / 8;
}

long model_file_bytes(const int *layer_sizes, int num_layers, int bits) {
    if (!layer_sizes || num_layers < 2 || !model_valid_bits(bits)) {
        return -1;
    }
    uint64_t header = 3 * sizeof(uint32_t) + (uint64_t)num_layers * sizeof(int32_t) +
                      (bits == 64 ? 0 : sizeof(uint32_t));
    return (long)(header + payload_bytes(layer_sizes, num_layers, bits));
}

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

/* One weight matrix or bias vector. */
typedef struct {
    double *values;
    size_t count;
} Tensor;

/* List every tensor in file order: all weight matrices, then all biases. */
static int tensors(const Net *net, Tensor *list) {
    int count = 0;
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        list[count++] = (Tensor){net->weights[layer],
                                 (size_t)net->layer_sizes[layer] *
                                     (size_t)net->layer_sizes[layer + 1]};
    }
    for (int layer = 0; layer < net->num_layers - 1; layer++) {
        list[count++] = (Tensor){net->biases[layer], (size_t)net->layer_sizes[layer + 1]};
    }
    return count;
}

/* Packs signed integers into a byte stream, least significant bit first. */
typedef struct {
    FILE *file;
    unsigned int buffer;
    int filled;
} BitWriter;

static int write_bits(BitWriter *writer, uint32_t value, int bits) {
    for (int bit = 0; bit < bits; bit++) {
        writer->buffer |= ((value >> bit) & 1u) << writer->filled;
        if (++writer->filled == 8) {
            if (fputc((int)writer->buffer, writer->file) == EOF) {
                return -1;
            }
            writer->buffer = 0;
            writer->filled = 0;
        }
    }
    return 0;
}

static int flush_bits(BitWriter *writer) {
    if (writer->filled > 0 && fputc((int)writer->buffer, writer->file) == EOF) {
        return -1;
    }
    writer->buffer = 0;
    writer->filled = 0;
    return 0;
}

/* One scale per tensor maps its largest magnitude to the largest integer. */
static float tensor_scale(const Tensor *tensor, int bits) {
    double largest = 0.0;
    for (size_t index = 0; index < tensor->count; index++) {
        largest = fmax(largest, fabs(tensor->values[index]));
    }
    return (float)(largest / ((1 << (bits - 1)) - 1));
}

static int32_t quantize(double value, float scale, int bits) {
    int32_t limit = (1 << (bits - 1)) - 1;
    if (scale == 0.0f) {
        return 0;
    }
    double level = round(value / scale);
    return (int32_t)fmax(-limit, fmin(limit, level));
}

static int write_reduced(FILE *file, const Net *net, int bits) {
    Tensor list[2 * MAX_MODEL_LAYERS];
    int count = tensors(net, list);
    if (bits == 32) {
        for (int t = 0; t < count; t++) {
            for (size_t index = 0; index < list[t].count; index++) {
                float value = (float)list[t].values[index];
                if (!isfinite(value) || write_items(file, &value, sizeof(value), 1) != 0) {
                    return -1;
                }
            }
        }
        return 0;
    }
    float scales[2 * MAX_MODEL_LAYERS];
    for (int t = 0; t < count; t++) {
        scales[t] = tensor_scale(&list[t], bits);
        if (!isfinite(scales[t]) || write_items(file, &scales[t], sizeof(float), 1) != 0) {
            return -1;
        }
    }
    BitWriter writer = {file, 0, 0};
    for (int t = 0; t < count; t++) {
        for (size_t index = 0; index < list[t].count; index++) {
            int32_t level = quantize(list[t].values[index], scales[t], bits);
            if (write_bits(&writer, (uint32_t)level, bits) != 0) {
                return -1;
            }
        }
    }
    return flush_bits(&writer);
}

int save_net(const Net *net, const char *filename) {
    return save_net_bits(net, filename, 64);
}

int save_net_bits(const Net *net, const char *filename, int bits) {
    if (!model_valid_bits(bits)) {
        fprintf(stderr, "Unsupported model precision: %d bits\n", bits);
        return -1;
    }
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
    uint32_t version = bits == 64 ? MODEL_VERSION_EXACT : MODEL_VERSION_REDUCED;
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
    if (bits == 64) {
        Tensor list[2 * MAX_MODEL_LAYERS];
        int count = tensors(net, list);
        for (int t = 0; status == 0 && t < count; t++) {
            status = write_items(file, list[t].values, sizeof(double), list[t].count);
        }
    } else if (status == 0) {
        uint32_t stored_bits = (uint32_t)bits;
        status = write_items(file, &stored_bits, sizeof(stored_bits), 1);
        if (status == 0) {
            status = write_reduced(file, net, bits);
        }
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
static int has_expected_payload(FILE *file, const int *sizes, int num_layers,
                                int bits) {
    long start = ftell(file);
    if (start < 0 || fseek(file, 0, SEEK_END) != 0) {
        return 0;
    }
    long end = ftell(file);
    if (end < start ||
        (uint64_t)(end - start) != payload_bytes(sizes, num_layers, bits)) {
        return 0;
    }
    return fseek(file, start, SEEK_SET) == 0;
}

static int read_bits(FILE *file, unsigned int *buffer, int *available,
                     int bits, int32_t *level) {
    uint32_t value = 0;
    for (int bit = 0; bit < bits; bit++) {
        if (*available == 0) {
            int byte = fgetc(file);
            if (byte == EOF) {
                return -1;
            }
            *buffer = (unsigned int)byte;
            *available = 8;
        }
        value |= (uint32_t)(*buffer & 1u) << bit;
        *buffer >>= 1;
        (*available)--;
    }
    /* Sign-extend from 'bits' wide. */
    uint32_t sign = UINT32_C(1) << (bits - 1);
    *level = (int32_t)(value ^ sign) - (int32_t)sign;
    return 0;
}

static int read_parameters(FILE *file, Net *net, int bits) {
    Tensor list[2 * MAX_MODEL_LAYERS];
    int count = tensors(net, list);
    if (bits == 64) {
        for (int t = 0; t < count; t++) {
            if (fread(list[t].values, sizeof(double), list[t].count, file) != list[t].count) {
                return -1;
            }
        }
        return 0;
    }
    if (bits == 32) {
        for (int t = 0; t < count; t++) {
            for (size_t index = 0; index < list[t].count; index++) {
                float value = 0.0f;
                if (fread(&value, sizeof(value), 1, file) != 1) {
                    return -1;
                }
                list[t].values[index] = value;
            }
        }
        return 0;
    }
    float scales[2 * MAX_MODEL_LAYERS];
    for (int t = 0; t < count; t++) {
        if (fread(&scales[t], sizeof(float), 1, file) != 1 ||
            !isfinite(scales[t]) || scales[t] < 0.0f) {
            return -1;
        }
    }
    unsigned int buffer = 0;
    int available = 0;
    for (int t = 0; t < count; t++) {
        for (size_t index = 0; index < list[t].count; index++) {
            int32_t level = 0;
            if (read_bits(file, &buffer, &available, bits, &level) != 0) {
                return -1;
            }
            list[t].values[index] = (double)level * scales[t];
        }
    }
    /* Padding in the final byte must be zero. */
    return buffer == 0 ? 0 : -1;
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
        (version != MODEL_VERSION_EXACT && version != MODEL_VERSION_REDUCED) ||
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

    int bits = 64;
    if (status == 0 && version == MODEL_VERSION_REDUCED) {
        uint32_t stored_bits = 0;
        if (fread(&stored_bits, sizeof(stored_bits), 1, file) != 1 ||
            stored_bits == 64 || !model_valid_bits((int)stored_bits)) {
            status = -1;
        }
        bits = (int)stored_bits;
    }

    /* Check the shape and payload on the same open file we will load. */
    if (status == 0 && accept_shape &&
        (!accept_shape(layer_sizes, num_layers) ||
         !has_expected_payload(file, layer_sizes, num_layers, bits))) {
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

    if (status == 0) {
        status = read_parameters(file, net, bits);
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
