#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "enl_rice.h"
#include "enl_search.h"
#include "inr_image.h"

#define CHECK(condition, message) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL: %s\n", message); \
        return EXIT_FAILURE; \
    } \
} while (0)

enum { SIDE = 6 };

static const uint8_t PIXELS[SIDE * SIDE] = {
    90, 92, 95,  99, 200, 201,
    91, 93, 96, 100, 202, 199,
    90, 94, 97, 101, 203, 198,
    10, 12, 95, 102, 255,   0,
    11, 13, 14, 100,   2, 254,
    12, 12, 16,  17,   1,   3};

/* PIXELS in every mode, written by a separate program that follows
 * docs/LOSSLESS.md. If one of these fails, files that people already have can
 * no longer be read. The codings land on every decision boundary: a score of 0,
 * a feature equal to the threshold, and votes on either side of the limit. */
static const struct {
    EnlCoding coding;
    const char *file;
} KNOWN_FILES[ENL_MODES] = {
    {{.mode = ENL_RAW},
     "454e4c3106006c9321d55a5c5f63c8c95b5d6064cac75a5e6165cbc60a0c5f66ff000b0d0e6402fe0c0c10110103"},
    {{.mode = ENL_ZLIB},
     "454e4c3106016c9321d578da8b8a894f3e71323a3621e5d4f1a8b8c4d4d3c7b878e2d3fe3370f3f2a530fde3e111"
     "10646406001ee50cc7"},
    {{.mode = ENL_ZLIB_RESIDUALS},
     "454e4c3106026c9321d578da8b62626649650401a6bfff9980d4bf0dff02984dd81819d7fbb3fe63fccfbcf63f1b"
     "009ebc0ac2"},
    {{.mode = ENL_ONE_RULE, .rules = {4}},
     "454e4c3106036c9321d50400b4a5b00195294a52a563494a53009f98050580c725200a1009ed4e51b0052c78"},
    {{.mode = ENL_THRESHOLD, .rules = {4, 32}, .feature = 1, .threshold = 1},
     "454e4c3106046c9321d50420010100b4a5b00195294a52a5402d002f00308032801a401cc0050006002f80331800"
     "b000d000e0064044006000600080008881"},
    {{.mode = ENL_LOCAL, .rules = {20, 9}},
     "454e4c3106056c9321d5140900b400b810401940764420a938ca52944027c028c029a4060052440142015969ca21"
     "0052800fe8"},
    {{.mode = ENL_LOCAL_THRESHOLD, .rules = {39, 10}, .feature = 3, .threshold = 6},
     "454e4c3106066c9321d5270a03065a2e1880195dab65d313afc568bc6274f9ca2005333206001930056423812609"
     "4403a0"},
    {{.mode = ENL_NETWORK, .rules = {3, 22},
      .network = {-8, 6, -3, -8, -4, -3, -4, 7, -5, -7, 2, 7, -5, -7, -1, -2, 0}},
     "454e4c3106076c9321d50316688ddc7c9b729bef003a1e0fc2337b6c2850a14487061428556013f60141c00d0caa"
     "00a1009e55d4f0052cb0"},
    {{.mode = ENL_HYBRID, .rules = {29, 3},
      .network = {2, -1, -1, 3, -2, 5, -3, 7, -6, 2, 0, 4, -5, -6, -2, -8, 0}},
     "454e4c3106086c9321d51d03f23f5e7d2a40ab8e0006924d401545155419b0e5555804fc60141300345915005080"
     "4f55753c0a6260"},
};

static size_t load_known_file(int mode, uint8_t *bytes) {
    const char *hex = KNOWN_FILES[mode].file;
    size_t length = strlen(hex) / 2;
    for (size_t i = 0; i < length; i++) {
        unsigned value = 0;
        sscanf(hex + 2 * i, "%2x", &value);
        bytes[i] = (uint8_t)value;
    }
    return length;
}

static int restores_pixels(const uint8_t *file, size_t length) {
    uint8_t decoded[ENL_MAX_PIXELS];
    memset(decoded, 0xA5, sizeof(decoded));  /* shows up if a pixel is used too early */
    return enl_read(file, length, decoded) == SIDE && memcmp(decoded, PIXELS, sizeof(PIXELS)) == 0;
}

static int is_rejected(const uint8_t *file, size_t length) {
    uint8_t decoded[ENL_MAX_PIXELS];
    return enl_read(file, length, decoded) == -1;
}

static int check_format(void) {
    CHECK(rice_length(101, 100, 1) == 3 && rice_length(101, 112, 1) == 16,
          "the example in docs/LOSSLESS.md costs 3 and 16 bits");
    /* Column 4 of row 1, where L is 100, U is 200 and D is 99. */
    const int features[ENL_FEATURES] = {4, 1, 100, 101, 100, 200, 5, 66};
    for (int feature = 0; feature < ENL_FEATURES; feature++) {
        CHECK(enl_feature(PIXELS, SIDE, 4, 1, feature) == features[feature],
              "the features are numbered as documented");
    }
    const int grid[SIDE] = {-16, -10, -4, 3, 9, 16};
    for (int i = 0; i < SIDE; i++) {
        CHECK(enl_grid(i, SIDE) == grid[i], "grid positions are rounded down");
    }
    for (int mode = 0; mode < ENL_MODES; mode++) {
        uint8_t file[ENL_MAX_BYTES];
        size_t length = load_known_file(mode, file);
        CHECK(restores_pixels(file, length), "a known file restores its image");
        if (mode == ENL_ZLIB || mode == ENL_ZLIB_RESIDUALS) {
            continue;  /* Another zlib version may compress differently. */
        }
        uint8_t written[ENL_MAX_BYTES];
        CHECK(enl_write(PIXELS, SIDE, &KNOWN_FILES[mode].coding, written) == (int)length &&
                  memcmp(written, file, length) == 0,
              "writing the image again gives the known file");
    }
    return EXIT_SUCCESS;
}

static int check_damaged_files(void) {
    uint8_t file[ENL_MAX_BYTES];
    for (int mode = 0; mode < ENL_MODES; mode++) {
        size_t length = load_known_file(mode, file);
        for (size_t shorter = 0; shorter < length; shorter++) {
            CHECK(is_rejected(file, shorter), "a truncated file is rejected");
        }
        file[length] = 0;
        CHECK(is_rejected(file, length + 1), "a file with an extra byte is rejected");
        for (size_t bit = 0; bit < 8 * length; bit++) {
            file[bit / 8] ^= (uint8_t)(1 << bit % 8);
            CHECK(is_rejected(file, length) || restores_pixels(file, length),
                  "a flipped bit never changes the image unnoticed");
            file[bit / 8] ^= (uint8_t)(1 << bit % 8);
        }
    }

    const struct {
        int mode;
        size_t position;
        uint8_t value;
        const char *message;
    } invalid[] = {
        {ENL_RAW, 4, 1, "a side below 2 is rejected"},
        {ENL_RAW, 4, 65, "a side above 64 is rejected"},
        {ENL_RAW, 5, ENL_MODES, "an unknown mode is rejected"},
        {ENL_LOCAL, 11, ENL_RULES, "an unknown rule is rejected"},
        {ENL_THRESHOLD, 12, ENL_FEATURES, "an unknown feature is rejected"},
        {ENL_NETWORK, 20, 0x1C, "bits after the last weight are rejected"},
    };
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
        size_t length = load_known_file(invalid[i].mode, file);
        file[invalid[i].position] = invalid[i].value;
        CHECK(is_rejected(file, length), invalid[i].message);
    }

    /* Codes that no encoder writes. They give the right pixels, so the checksum
     * cannot tell. The rules predict 0 everywhere. */
    const struct {
        uint8_t color;  /* of all four pixels */
        uint8_t rule;
        uint8_t payload[5];
        size_t length;
        const char *message;
    } unusual[] = {
        {255, 32, {0x00, 0x01, 0x54}, 3, "a small residual written in full is rejected"},
        {128, 39, {0x20, 0x1F, 0xEF, 0xF7, 0xF8}, 5, "a residual of 256 is rejected"},
    };
    for (size_t i = 0; i < sizeof(unusual) / sizeof(unusual[0]); i++) {
        uint8_t image[ENL_MIN_SIDE * ENL_MIN_SIDE];
        memset(image, unusual[i].color, sizeof(image));
        const EnlCoding coding = {.mode = ENL_ONE_RULE, .rules = {unusual[i].rule}};
        CHECK(enl_write(image, ENL_MIN_SIDE, &coding, file) > 0, "a plain image can be written");
        uint8_t *payload = file + enl_fixed_bytes(ENL_ONE_RULE);
        memcpy(payload, unusual[i].payload, unusual[i].length);
        CHECK(is_rejected(file, (size_t)(payload - file) + unusual[i].length), unusual[i].message);
    }
    return EXIT_SUCCESS;
}

static int check_search(void) {
    uint8_t heart[INR_PIXELS];
    for (int i = 0; i < INR_PIXELS; i++) {
        heart[i] = (uint8_t)lround(255.0 * inr_heart(i % INR_SIDE, i / INR_SIDE, INR_SIDE));
    }
    EnlResult quick;
    EnlResult full;
    CHECK(enl_search(heart, INR_SIDE, 0, &quick) == 0 && enl_search(heart, INR_SIDE, 1, &full) == 0,
          "the heart can be compressed");
    CHECK(full.bound[ENL_NETWORK] == 292 && full.bound[ENL_HYBRID] == 333,
          "the bounds for the heart match docs/LOSSLESS.md");
    CHECK(quick.bytes[ENL_NETWORK] == 0 && quick.bytes[ENL_HYBRID] == 0,
          "training is skipped where no network could win");
    CHECK(full.bytes[ENL_NETWORK] >= 292 && full.bytes[ENL_HYBRID] >= 333,
          "no trained network beats the bound");
    CHECK(quick.length == full.length && quick.mode == full.mode &&
              memcmp(quick.stream, full.stream, (size_t)full.length) == 0,
          "skipping the training does not change the file");
    for (int mode = 0; mode < ENL_MODES; mode++) {
        CHECK(full.length <= full.bytes[mode], "the smallest file is chosen");
    }

    const uint8_t noise[] = {17, 201, 94, 130};
    CHECK(enl_search(noise, ENL_MIN_SIDE, 0, &quick) == 0 && quick.mode == ENL_RAW &&
              quick.length == ENL_HEADER_BYTES + 4,
          "a tiny image is stored as it is");
    return EXIT_SUCCESS;
}

int main(void) {
    CHECK(check_format() == EXIT_SUCCESS, "files follow the documented format");
    CHECK(check_damaged_files() == EXIT_SUCCESS, "damaged files are detected");
    CHECK(check_search() == EXIT_SUCCESS, "the search finds the smallest file");
    printf("All ENL1 tests passed.\n");
    return EXIT_SUCCESS;
}
