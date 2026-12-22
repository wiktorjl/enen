#include <ctype.h>
#include <math.h>
#include <stdio.h>

#include "io/atomic_file.h"
#include "io/pgm.h"

/* Header fields are separated by whitespace, and '#' starts a comment. The
 * single character after the number is consumed, as P5 requires. */
static int read_number(FILE *stream, int *value) {
    int c = getc(stream);
    while (isspace(c) || c == '#') {
        if (c == '#') {
            while (c != '\n' && c != EOF) {
                c = getc(stream);
            }
        }
        c = getc(stream);
    }
    if (!isdigit(c)) {
        return -1;
    }
    long number = 0;
    while (isdigit(c)) {
        number = 10 * number + (c - '0');
        if (number > 1000000) {
            return -1;
        }
        c = getc(stream);
    }
    if (c != EOF && !isspace(c)) {
        return -1;
    }
    *value = (int)number;
    return 0;
}

int load_pgm(const char *path, double *pixels, int max_pixels, int *width, int *height) {
    FILE *stream = fopen(path, "rb");
    if (!stream) {
        perror(path);
        return -1;
    }
    int p = getc(stream);
    int kind = getc(stream);
    int maximum = 0;
    if (p != 'P' || (kind != '2' && kind != '5') || read_number(stream, width) != 0 ||
        read_number(stream, height) != 0 || read_number(stream, &maximum) != 0 ||
        *width < 1 || *height < 1 || maximum < 1 || maximum > 255) {
        fprintf(stderr, "%s: not an 8-bit grayscale PGM image\n", path);
        goto fail;
    }
    if (*width > max_pixels / *height) {
        fprintf(stderr, "%s: %dx%d is too large\n", path, *width, *height);
        goto fail;
    }
    for (int i = 0; i < *width * *height; i++) {
        int value = -1;
        if (kind == '5') {
            value = getc(stream);
        } else if (read_number(stream, &value) != 0) {
            value = -1;
        }
        if (value < 0 || value > maximum) {
            fprintf(stderr, "%s: pixel data is truncated or out of range\n", path);
            goto fail;
        }
        pixels[i] = (double)value / maximum;
    }
    fclose(stream);
    return 0;

fail:
    fclose(stream);
    return -1;
}

int save_pgm(const char *path, const double *pixels, int width, int height) {
    AtomicFile file;
    if (open_atomic_file(&file, path) != 0) {
        return -1;
    }
    int ok = fprintf(file.stream, "P5\n%d %d\n255\n", width, height) > 0;
    for (int i = 0; ok && i < width * height; i++) {
        ok = putc((int)lround(255.0 * pixels[i]), file.stream) != EOF;
    }
    if (!ok) {
        perror(path);
        discard_atomic_file(&file);
        return -1;
    }
    return commit_atomic_file(&file);
}
