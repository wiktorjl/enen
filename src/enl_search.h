#ifndef ENL_SEARCH_H
#define ENL_SEARCH_H

#include "enl.h"

typedef struct {
    EnlMode mode;                    /* the mode with the smallest file */
    int length;
    uint8_t stream[ENL_MAX_BYTES];   /* that file */
    int bytes[ENL_MODES];            /* file size in every mode, 0 if skipped */
    int bound[ENL_MODES];            /* the best any network could do, 0 without one */
} EnlResult;

/* Try every mode and keep the smallest file, preferring simpler modes in a
 * tie. Training is skipped where even a perfect network would lose, unless
 * always_train is set. That changes the time and the sizes reported, never
 * the file. Returns -1 if memory runs out, zlib fails, or a file does not
 * restore the image, which would be a bug in the codec. */
int enl_search(const uint8_t *pixels, int side, int always_train, EnlResult *result);

/* Xorshift. Unlike rand(), it gives the same numbers with every C library. The
 * state must not be zero. */
uint32_t enl_random(uint32_t *state);

#endif
