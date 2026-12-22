#ifndef PGM_H
#define PGM_H

/* PGM is the simplest common grayscale image format: a short text header
 * ("P5 width height maxval") followed by one byte per pixel. */

/* Read a P5 (binary) or P2 (text) image with maxval up to 255 and at most
 * max_pixels pixels into brightness values in [0, 1]. */
int load_pgm(const char *path, double *pixels, int max_pixels, int *width, int *height);

/* Write brightness values in [0, 1] as an 8-bit P5 image. An existing file
 * is replaced only after the new one is complete. */
int save_pgm(const char *path, const double *pixels, int width, int height);

#endif
