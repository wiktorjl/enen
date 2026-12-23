#ifndef ENL_RICE_H
#define ENL_RICE_H

#include <stddef.h>
#include <stdint.h>

/* A capped Golomb-Rice code for residuals. A residual is the difference between
 * a pixel and its prediction. Small ones take few bits, and none takes more
 * than 16. The parameter k, from 0 to 7, says how large "small" is. */

/* Both start at the first bit of 'bytes', most significant bit first. */
typedef struct {
    uint8_t *bytes;  /* must start out as zeros */
    size_t bit;      /* bits written so far */
} BitWriter;

typedef struct {
    const uint8_t *bytes;
    size_t length;
    size_t bit;      /* bits read so far, which can pass the end */
} BitReader;

/* Bits that rice_write() will use. */
int rice_length(int pixel, int prediction, int k);

void rice_write(BitWriter *writer, int pixel, int prediction, int k);

/* Returns the pixel, or -1 for a code that rice_write() never produces. Past
 * the end every bit reads as zero, so a caller must finish with rice_at_end(). */
int rice_read(BitReader *reader, int prediction, int k);

/* True if reading stopped in the last byte with only zero bits left in it. */
int rice_at_end(const BitReader *reader);

#endif
