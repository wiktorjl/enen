#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/enl_experiment.h"
#include "enl_rice.h"
#include "enl_search.h"
#include "inr_image.h"
#include "io/pgm.h"

typedef enum {
    HEART, RINGS, HORIZONTAL, DIAGONAL, DIAMOND, CIRCLE, CHECKERBOARD, NOISE, IMAGES
} Image;

static const char *const IMAGE_NAMES[IMAGES] = {
    "heart", "rings", "horizontal", "diagonal", "diamond", "circle", "checkerboard", "noise"};

/* Xorshift. Unlike rand(), it gives every C library the same images. The
 * state must not be zero. */
static uint32_t next_random(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

/* The regions where a pattern copies the left pixel instead of the upper one. */
static int copies_left(Image image, int x, int y) {
    /* Distances from the center, in half pixels. */
    int across = abs(2 * x - (ENL_MAX_SIDE - 1));
    int down = abs(2 * y - (ENL_MAX_SIDE - 1));
    switch (image) {
    case HORIZONTAL:
        return y < 32;
    case DIAGONAL:
        return x + y < 64;
    case DIAMOND:
        return across + down < 2 * 28;
    case CIRCLE:
        return across * across + down * down < 2 * 24 * 2 * 24;
    default:
        return (x / 8 + y / 8) % 2;
    }
}

/* Random pixels, or a pattern: random first row and column, and then copies
 * that are off by up to 2. Each pattern suits a different rule in each region,
 * so these are friendly tests for choosing between rules. */
static void draw_random(Image image, uint32_t seed, uint8_t *pixels) {
    for (int i = 0; i < ENL_MAX_PIXELS; i++) {
        int x = i % ENL_MAX_SIDE;
        int y = i / ENL_MAX_SIDE;
        uint32_t random = next_random(&seed);
        if (image == NOISE || x == 0 || y == 0) {
            pixels[i] = (uint8_t)random;
        } else {
            int source = copies_left(image, x, y) ? i - 1 : i - ENL_MAX_SIDE;
            pixels[i] = (uint8_t)(pixels[source] + (int)(random % 5) - 2);
        }
    }
}

/* Returns the side. */
static int draw(Image image, uint32_t seed, uint8_t *pixels) {
    if (image != HEART && image != RINGS) {
        draw_random(image, seed, pixels);
        return ENL_MAX_SIDE;
    }
    for (int i = 0; i < INR_PIXELS; i++) {
        int x = i % INR_SIDE;
        int y = i / INR_SIDE;
        double brightness = image == HEART
                                ? inr_heart(x, y, INR_SIDE)
                                : 0.5 + 0.5 * cos(1.2 * hypot(x - 15.5, y - 15.5));
        pixels[i] = (uint8_t)lround(255.0 * brightness);
    }
    return INR_SIDE;
}

static int benchmark_image(Image image, uint32_t seed) {
    uint8_t pixels[ENL_MAX_PIXELS];
    int side = draw(image, seed, pixels);
    EnlResult result;
    if (enl_search(pixels, side, 1, &result) != 0) {
        return -1;
    }
    int conventional = result.bytes[ENL_RAW];
    for (int mode = 0; mode < ENL_MODES; mode++) {
        if (!enl_modes[mode].network && result.bytes[mode] < conventional) {
            conventional = result.bytes[mode];
        }
    }
    printf("%-14s%12d%9d%8d   %s\n", IMAGE_NAMES[image], conventional,
           result.bytes[ENL_NETWORK], result.bytes[ENL_HYBRID], enl_modes[result.mode].name);
    return 0;
}

/* Returns 0, which is no valid seed, if the text is not one. */
static uint32_t parse_seed(const char *text) {
    char *end;
    errno = 0;
    unsigned long seed = strtoul(text, &end, 10);
    if (errno || !isdigit((unsigned char)text[0]) || *end || seed < 1 || seed > UINT32_MAX) {
        fprintf(stderr, "The seed must be a whole number from 1 to %lu\n",
                (unsigned long)UINT32_MAX);
        return 0;
    }
    return (uint32_t)seed;
}

/* Returns IMAGES if there is no such image. */
static Image find_image(const char *name) {
    for (int image = 0; image < IMAGES; image++) {
        if (strcmp(name, IMAGE_NAMES[image]) == 0) {
            return (Image)image;
        }
    }
    fprintf(stderr, "Unknown image '%s'. Choose one of:", name);
    for (int image = 0; image < IMAGES; image++) {
        fprintf(stderr, " %s", IMAGE_NAMES[image]);
    }
    fputc('\n', stderr);
    return IMAGES;
}

int enl_benchmark(const char *seed_text, const char *name) {
    uint32_t seed = parse_seed(seed_text);
    if (seed == 0) {
        return EXIT_FAILURE;
    }
    if (name) {
        Image image = find_image(name);
        return image != IMAGES && benchmark_image(image, seed) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    printf("Complete file sizes in bytes, seed %lu\n", (unsigned long)seed);
    printf("%-14s%12s%9s%8s   %s\n", "Image", "Conventional", "Network", "Hybrid", "Winner");
    for (int image = 0; image < IMAGES; image++) {
        if (benchmark_image((Image)image, seed) != 0) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

int enl_draw(const char *name, const char *path, const char *seed_text) {
    uint32_t seed = parse_seed(seed_text);
    Image image = find_image(name);
    if (seed == 0 || image == IMAGES) {
        return EXIT_FAILURE;
    }
    uint8_t pixels[ENL_MAX_PIXELS];
    int side = draw(image, seed, pixels);
    if (save_new_pgm(path, pixels, side, side) != 0) {
        return EXIT_FAILURE;
    }
    printf("Wrote %s (%dx%d)\n", path, side, side);
    return EXIT_SUCCESS;
}

/* Every pixel after every prediction, with every setting of the code. */
static int test_residual_code(void) {
    for (int k = 0; k < 8; k++) {
        for (int i = 0; i < 256 * 256; i++) {
            int pixel = i % 256;
            int prediction = i / 256;
            uint8_t bytes[2] = {0};
            BitWriter writer = {.bytes = bytes};
            rice_write(&writer, pixel, prediction, k);
            BitReader reader = {.bytes = bytes, .length = (writer.bit + 7) / 8};
            if (writer.bit != (size_t)rice_length(pixel, prediction, k) ||
                rice_read(&reader, prediction, k) != pixel || reader.bit != writer.bit) {
                fprintf(stderr, "Pixel %d after prediction %d is wrong with k = %d\n",
                        pixel, prediction, k);
                return -1;
            }
        }
    }
    return 0;
}

/* Smooth stretches and jumps, written with random rules and weights. */
static int test_image(EnlMode mode, int side, uint32_t *random) {
    uint8_t pixels[ENL_MAX_PIXELS];
    for (int i = 0; i < side * side; i++) {
        uint32_t value = next_random(random);
        pixels[i] = (uint8_t)(i == 0 || value % 8 == 0 ? value >> 8
                                                       : pixels[i - 1] + (value >> 8) % 5 - 2);
    }
    EnlCoding coding = {.mode = mode,
                        .rules = {(uint8_t)(next_random(random) % ENL_RULES),
                                  (uint8_t)(next_random(random) % ENL_RULES)},
                        .feature = (uint8_t)(next_random(random) % ENL_FEATURES),
                        .threshold = (uint8_t)(next_random(random) % ENL_MAX_SIDE)};
    for (int i = 0; i < ENL_WEIGHTS; i++) {
        coding.network[i] = (int8_t)((int)(next_random(random) % 16) - 8);
    }

    uint8_t stream[ENL_MAX_BYTES];
    uint8_t decoded[ENL_MAX_PIXELS];
    int length = enl_write(pixels, side, &coding, stream);
    int restored = length > 0 && enl_read(stream, (size_t)length, decoded) == side &&
                   memcmp(decoded, pixels, (size_t)(side * side)) == 0;
    int rejects_truncated = restored && enl_read(stream, (size_t)length - 1, decoded) == -1;
    stream[6] ^= 1;  /* the checksum */
    int rejects_altered = restored && enl_read(stream, (size_t)length, decoded) == -1;
    if (!restored || !rejects_truncated || !rejects_altered) {
        fprintf(stderr, "Mode %d at %dx%d: %s\n", mode, side, side,
                !restored ? "the image changed"
                          : !rejects_truncated ? "a truncated file was accepted"
                                               : "a wrong checksum was accepted");
        return -1;
    }
    return 0;
}

int enl_self_test(void) {
    if (test_residual_code() != 0) {
        return EXIT_FAILURE;
    }
    uint32_t random = 1;
    int images = 0;
    for (int side = ENL_MIN_SIDE; side <= ENL_MAX_SIDE; side++) {
        for (int mode = 0; mode < ENL_MODES; mode++) {
            if (test_image((EnlMode)mode, side, &random) != 0) {
                return EXIT_FAILURE;
            }
            images++;
        }
    }
    printf("All %d residual codes and %d images were restored exactly.\n", 8 * 256 * 256, images);
    printf("Every truncated file and wrong checksum was rejected.\n");
    return EXIT_SUCCESS;
}
