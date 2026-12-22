#include <string.h>
#include <zlib.h>

#include "enl.h"
#include "enl_rice.h"

/*
 * A file contains, in order and without padding:
 *
 *   4 bytes  "ENL1"
 *   1 byte   side; the image has side * side pixels
 *   1 byte   mode
 *   4 bytes  CRC-32 of the pixels, least significant byte first
 *   then     what the mode records, see write_parameters()
 *   then     the payload, which runs to the end of the file
 */

const EnlModeInfo enl_modes[ENL_MODES] = {
    [ENL_RAW] = {.name = "Raw"},
    [ENL_ZLIB] = {.name = "zlib"},
    [ENL_ZLIB_RESIDUALS] = {.name = "zlib on residuals"},
    [ENL_ONE_RULE] = {.name = "One rule", .rules = 1},
    [ENL_THRESHOLD] = {.name = "One threshold", .rules = 2, .threshold = 1},
    [ENL_LOCAL] = {.name = "Local", .rules = 2, .vote = 1},
    [ENL_LOCAL_THRESHOLD] =
        {.name = "Local + threshold", .rules = 2, .vote = 1, .close = 3, .threshold = 1},
    [ENL_NETWORK] = {.name = "Network", .rules = 2, .network = 1},
    [ENL_HYBRID] = {.name = "Hybrid", .rules = 2, .vote = 1, .close = 3, .network = 1},
};

int enl_fixed_bytes(EnlMode mode) {
    const EnlModeInfo *info = &enl_modes[mode];
    return ENL_HEADER_BYTES + info->rules + 2 * info->threshold +
           ENL_NETWORK_BYTES * info->network;
}

/* Pixels outside the image count as zero. */
typedef struct {
    int left;
    int up;
    int corner;
} Neighbors;

static Neighbors neighbors_of(const uint8_t *pixels, int side, int x, int y) {
    const uint8_t *pixel = &pixels[y * side + x];
    return (Neighbors){
        .left = x > 0 ? pixel[-1] : 0,
        .up = y > 0 ? pixel[-side] : 0,
        .corner = x > 0 && y > 0 ? pixel[-side - 1] : 0,
    };
}

static int smaller(int a, int b) {
    return a < b ? a : b;
}

static int larger(int a, int b) {
    return a > b ? a : b;
}

static int predict(const uint8_t *pixels, int side, int x, int y, int predictor) {
    Neighbors near = neighbors_of(pixels, side, x, y);
    /* Continue the slope of the three known pixels. */
    int plane = near.left + near.up - near.corner;
    switch (predictor) {
    case 0:
        /* The median of left, up and plane follows an edge in either direction. */
        return larger(smaller(near.left, near.up),
                      smaller(larger(near.left, near.up), plane));
    case 1:
        return near.left;
    case 2:
        return near.up;
    case 3:
        return larger(0, smaller(255, plane));
    default:
        return 0;
    }
}

int enl_rule_bits(const uint8_t *pixels, int side, int x, int y, int rule) {
    return rice_length(pixels[y * side + x], predict(pixels, side, x, y, rule / 8), rule % 8);
}

int enl_feature(const uint8_t *pixels, int side, int x, int y, int feature) {
    Neighbors near = neighbors_of(pixels, side, x, y);
    int low = smaller(near.left, near.up);
    int high = larger(near.left, near.up);
    switch (feature) {
    case 0:
        return x;
    case 1:
        return y;
    case 2:
        return high - low;
    case 3:
        return larger(high, near.corner) - smaller(low, near.corner);
    case 4:
        return near.left;
    case 5:
        return near.up;
    case 6:
        return x + y;
    default:
        return x - y + ENL_MAX_SIDE - 1;
    }
}

int enl_grid(int coordinate, int side) {
    return 2 * ENL_GRID_LIMIT * coordinate / (side - 1) - ENL_GRID_LIMIT;
}

/* Integers keep every machine's decisions the same. A decoder that rounded
 * one score differently would pick the wrong rule and lose its place. */
int enl_network_score(const int8_t *network, int grid_x, int grid_y) {
    int score = 64 * network[ENL_WEIGHTS - 1];
    for (const int8_t *unit = network; unit < network + ENL_WEIGHTS - 1; unit += 4) {
        int sum = unit[0] * grid_x + unit[1] * grid_y + 8 * unit[2];
        score += unit[3] * larger(0, sum);  /* ReLU */
    }
    return score;
}

/* Bits that B would have saved over A on the left and upper pixels. Which rule
 * really wrote them does not matter. */
static int neighbors_vote(const EnlCoding *coding, const uint8_t *pixels, int side, int x, int y) {
    int saved = 0;
    if (x > 0) {
        saved += enl_rule_bits(pixels, side, x - 1, y, coding->rules[0]) -
                 enl_rule_bits(pixels, side, x - 1, y, coding->rules[1]);
    }
    if (y > 0) {
        saved += enl_rule_bits(pixels, side, x, y - 1, coding->rules[0]) -
                 enl_rule_bits(pixels, side, x, y - 1, coding->rules[1]);
    }
    return saved;
}

/* Pick the rule for the pixel at (x, y). The decoder calls this before it
 * knows that pixel, so the answer may depend on earlier pixels only. */
static int choose_rule(const EnlCoding *coding, const uint8_t *pixels, int side, int x, int y) {
    const EnlModeInfo *mode = &enl_modes[coding->mode];
    int choose_b = 0;
    if (mode->threshold) {
        choose_b = enl_feature(pixels, side, x, y, coding->feature) > coding->threshold;
    } else if (mode->network) {
        choose_b = enl_network_score(coding->network, enl_grid(x, side), enl_grid(y, side)) > 0;
    }
    if (mode->vote) {
        int saved = neighbors_vote(coding, pixels, side, x, y);
        if (saved > mode->close) {
            choose_b = 1;
        } else if (saved < -mode->close) {
            choose_b = 0;
        }
    }
    return coding->rules[choose_b];
}

/* The rules, then a feature and its threshold, or a network packed into four
 * bits per weight with the first of each two in the low half of the byte. */
static void write_parameters(const EnlCoding *coding, uint8_t *bytes) {
    const EnlModeInfo *mode = &enl_modes[coding->mode];
    memcpy(bytes, coding->rules, (size_t)mode->rules);
    bytes += mode->rules;
    if (mode->threshold) {
        bytes[0] = coding->feature;
        bytes[1] = coding->threshold;
    }
    for (int i = 0; mode->network && i < ENL_WEIGHTS; i++) {
        bytes[i / 2] |= (uint8_t)((coding->network[i] & 15) << 4 * (i % 2));
    }
}

static int read_parameters(EnlCoding *coding, const uint8_t *bytes) {
    const EnlModeInfo *mode = &enl_modes[coding->mode];
    memcpy(coding->rules, bytes, (size_t)mode->rules);
    bytes += mode->rules;
    if (mode->threshold) {
        coding->feature = bytes[0];
        coding->threshold = bytes[1];
    }
    for (int i = 0; mode->network && i < ENL_WEIGHTS; i++) {
        int four_bits = bytes[i / 2] >> 4 * (i % 2) & 15;
        coding->network[i] = (int8_t)(four_bits < 8 ? four_bits : four_bits - 16);
    }
    int unused_bits = mode->network ? bytes[ENL_NETWORK_BYTES - 1] >> 4 : 0;
    return coding->rules[0] < ENL_RULES && coding->rules[1] < ENL_RULES &&
           coding->feature < ENL_FEATURES && unused_bits == 0 ? 0 : -1;
}

/* Returns the length, or -1. */
static int write_zlib(const uint8_t *bytes, int count, uint8_t *payload) {
    uLongf length = ENL_MAX_BYTES - ENL_HEADER_BYTES;
    int status = compress2(payload, &length, bytes, (uLong)count, Z_BEST_COMPRESSION);
    return status == Z_OK ? (int)length : -1;
}

static int read_zlib(const uint8_t *payload, size_t length, uint8_t *bytes, int count) {
    uLongf written = (uLongf)count;
    uLong consumed = (uLong)length;
    return uncompress2(bytes, &written, payload, &consumed) == Z_OK &&
           written == (uLongf)count && consumed == (uLong)length ? 0 : -1;
}

/* Write every pixel's residual with the rule chosen for it. Returns the length. */
static int write_residuals(const EnlCoding *coding, const uint8_t *pixels, int side,
                           uint8_t *payload) {
    BitWriter writer = {.bytes = payload};
    for (int i = 0; i < side * side; i++) {
        int rule = choose_rule(coding, pixels, side, i % side, i / side);
        int prediction = predict(pixels, side, i % side, i / side, rule / 8);
        rice_write(&writer, pixels[i], prediction, rule % 8);
    }
    return (int)((writer.bit + 7) / 8);
}

/* Each pixel read here helps to predict the next ones and to choose their rules. */
static int read_residuals(const EnlCoding *coding, const uint8_t *payload, size_t length,
                          uint8_t *pixels, int side) {
    BitReader reader = {.bytes = payload, .length = length};
    for (int i = 0; i < side * side; i++) {
        int rule = choose_rule(coding, pixels, side, i % side, i / side);
        int prediction = predict(pixels, side, i % side, i / side, rule / 8);
        int pixel = rice_read(&reader, prediction, rule % 8);
        if (pixel < 0) {
            return -1;
        }
        pixels[i] = (uint8_t)pixel;
    }
    return rice_at_end(&reader) ? 0 : -1;
}

/* Returns the length, or -1. */
static int write_payload(const EnlCoding *coding, const uint8_t *pixels, int side,
                         uint8_t *payload) {
    int count = side * side;
    uint8_t residuals[ENL_MAX_PIXELS];
    switch (coding->mode) {
    case ENL_RAW:
        memcpy(payload, pixels, (size_t)count);
        return count;
    case ENL_ZLIB:
        return write_zlib(pixels, count, payload);
    case ENL_ZLIB_RESIDUALS:
        for (int i = 0; i < count; i++) {
            residuals[i] = (uint8_t)(pixels[i] - predict(pixels, side, i % side, i / side, 0));
        }
        return write_zlib(residuals, count, payload);
    default:
        return write_residuals(coding, pixels, side, payload);
    }
}

static int read_payload(const EnlCoding *coding, const uint8_t *payload, size_t length,
                        uint8_t *pixels, int side) {
    int count = side * side;
    uint8_t residuals[ENL_MAX_PIXELS];
    switch (coding->mode) {
    case ENL_RAW:
        if (length != (size_t)count) {
            return -1;
        }
        memcpy(pixels, payload, length);
        return 0;
    case ENL_ZLIB:
        return read_zlib(payload, length, pixels, count);
    case ENL_ZLIB_RESIDUALS:
        if (read_zlib(payload, length, residuals, count) != 0) {
            return -1;
        }
        for (int i = 0; i < count; i++) {
            pixels[i] = (uint8_t)(residuals[i] + predict(pixels, side, i % side, i / side, 0));
        }
        return 0;
    default:
        return read_residuals(coding, payload, length, pixels, side);
    }
}

static uint32_t checksum(const uint8_t *pixels, int side) {
    return (uint32_t)crc32(0, pixels, (uInt)(side * side));
}

int enl_write(const uint8_t *pixels, int side, const EnlCoding *coding, uint8_t *stream) {
    memset(stream, 0, ENL_MAX_BYTES);
    memcpy(stream, "ENL1", 4);
    stream[4] = (uint8_t)side;
    stream[5] = (uint8_t)coding->mode;
    uint32_t sum = checksum(pixels, side);
    for (int i = 0; i < 4; i++) {
        stream[6 + i] = (uint8_t)(sum >> 8 * i);
    }
    write_parameters(coding, stream + ENL_HEADER_BYTES);
    int fixed_bytes = enl_fixed_bytes(coding->mode);
    int payload_bytes = write_payload(coding, pixels, side, stream + fixed_bytes);
    return payload_bytes < 0 ? -1 : fixed_bytes + payload_bytes;
}

int enl_read(const uint8_t *stream, size_t length, uint8_t *pixels) {
    if (length < ENL_HEADER_BYTES || memcmp(stream, "ENL1", 4) != 0) {
        return -1;
    }
    int side = stream[4];
    if (side < ENL_MIN_SIDE || side > ENL_MAX_SIDE || stream[5] >= ENL_MODES) {
        return -1;
    }
    EnlCoding coding = {.mode = (EnlMode)stream[5]};
    size_t fixed_bytes = (size_t)enl_fixed_bytes(coding.mode);
    if (length < fixed_bytes || read_parameters(&coding, stream + ENL_HEADER_BYTES) != 0 ||
        read_payload(&coding, stream + fixed_bytes, length - fixed_bytes, pixels, side) != 0) {
        return -1;
    }
    uint32_t stored_sum = 0;
    for (int i = 0; i < 4; i++) {
        stored_sum |= (uint32_t)stream[6 + i] << 8 * i;
    }
    return stored_sum == checksum(pixels, side) ? side : -1;
}
