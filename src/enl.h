#ifndef ENL_H
#define ENL_H

#include <stddef.h>
#include <stdint.h>

/* ENL1 stores a small square grayscale image without changing a pixel. It
 * predicts each pixel from earlier ones and writes only the residual, the
 * difference between the two. A "rule" is one way to do that: one of five
 * predictors, paired with one of eight settings of the code for residuals.
 * Most modes switch between two rules, A and B, and differ in what makes the
 * choice. The full format is in docs/LOSSLESS.md. */
enum {
    ENL_MIN_SIDE = 2,
    ENL_MAX_SIDE = 64,
    ENL_MAX_PIXELS = ENL_MAX_SIDE * ENL_MAX_SIDE,
    ENL_HEADER_BYTES = 10,
    ENL_RULES = 5 * 8,      /* rule = 8 * predictor + k */
    ENL_FEATURES = 8,
    ENL_GRID_LIMIT = 16,    /* The network sees coordinates from -16 to 16. */
    ENL_WEIGHTS = 4 * 4 + 1,
    ENL_NETWORK_BYTES = (ENL_WEIGHTS + 1) / 2,
    /* Two rules, a network, and no pixel over 16 bits. */
    ENL_MAX_BYTES = ENL_HEADER_BYTES + 2 + ENL_NETWORK_BYTES + 2 * ENL_MAX_PIXELS,
};

/* The numbers are part of the file format. */
typedef enum {
    ENL_RAW,              /* the pixels themselves */
    ENL_ZLIB,             /* zlib on the pixels */
    ENL_ZLIB_RESIDUALS,   /* zlib on the residuals of predictor 0 */
    ENL_ONE_RULE,         /* rule A everywhere */
    ENL_THRESHOLD,        /* B where a feature is above a threshold */
    ENL_LOCAL,            /* whichever rule suits the left and upper pixels */
    ENL_LOCAL_THRESHOLD,  /* the same, with a threshold for close votes */
    ENL_NETWORK,          /* B where the network's score is positive */
    ENL_HYBRID,           /* the neighbors' vote, with the network for close ones */
    ENL_MODES
} EnlMode;

/* How each mode decides between A and B. The file records the rules, and the
 * threshold or the network. The vote needs nothing but earlier pixels. */
typedef struct {
    const char *name;
    int rules;       /* 0, 1 or 2 */
    int vote;        /* The neighbors vote first. */
    int close;       /* A vote decides if it is won by more bits than this. */
    int threshold;   /* A threshold decides the rest. */
    int network;     /* A network decides the rest. */
} EnlModeInfo;

extern const EnlModeInfo enl_modes[ENL_MODES];

/* One way to write an image. A mode ignores the fields it does not record.
 * The network has four hidden units with wx, wy, b and v each, then the output
 * bias. All 17 are integers from -8 to 7. */
typedef struct {
    EnlMode mode;
    uint8_t rules[2];     /* A, B */
    uint8_t feature;
    uint8_t threshold;
    int8_t network[ENL_WEIGHTS];
} EnlCoding;

/* Bytes before the payload: the header and what the mode records. */
int enl_fixed_bytes(EnlMode mode);

/* Bits the rule needs for the pixel in column x and row y. */
int enl_rule_bits(const uint8_t *pixels, int side, int x, int y, int rule);

/* A number from 0 to 255 known before the pixel at (x, y) is. */
int enl_feature(const uint8_t *pixels, int side, int x, int y, int feature);

/* Stretch a column or row number to -16...16, whatever the image size. */
int enl_grid(int coordinate, int side);

/* The network's opinion at a grid position. Positive means B. */
int enl_network_score(const int8_t *network, int grid_x, int grid_y);

/* Write the image into 'stream', which holds ENL_MAX_BYTES. Returns the
 * length, or -1 if zlib fails. */
int enl_write(const uint8_t *pixels, int side, const EnlCoding *coding, uint8_t *stream);

/* Read the image into 'pixels', which holds ENL_MAX_PIXELS. Returns its side,
 * or -1 if the stream is damaged, incomplete, or not ENL1. */
int enl_read(const uint8_t *stream, size_t length, uint8_t *pixels);

#endif
