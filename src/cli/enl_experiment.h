#ifndef ENL_EXPERIMENT_H
#define ENL_EXPERIMENT_H

/* "enen_gate test": send every pixel, prediction and k through the residual
 * code, and an image through every mode at every size. Returns an exit status. */
int enl_self_test(void);

/* "enen_gate bench [SEED [IMAGE]]": compare the modes on the built-in images,
 * all of them if 'image' is NULL. Returns an exit status. */
int enl_benchmark(const char *seed, const char *image);

/* "enen_gate draw IMAGE FILE.pgm [SEED]": save a built-in image. Returns an
 * exit status. */
int enl_draw(const char *image, const char *path, const char *seed);

#endif
