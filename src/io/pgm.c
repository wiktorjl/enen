#include <ctype.h>
#include <math.h>
#include <stdio.h>

#include "io/atomic_file.h"
#include "io/new_file.h"
#include "io/pgm.h"

/* An open image, positioned at the next sample. */
typedef struct {
    const char *path;
    FILE *stream;
    int kind;     /* '2' for text samples, '5' for bytes */
    int width;
    int height;
    int maximum;  /* the sample value that means white */
} PgmFile;

/* Skip whitespace and comments, which run from '#' to the end of the line.
 * Returns the first character after them. */
static int skip_blanks(FILE *stream) {
    int c = getc(stream);
    while (isspace(c) || c == '#') {
        if (c == '#') {
            while (c != '\n' && c != EOF) {
                c = getc(stream);
            }
        }
        c = getc(stream);
    }
    return c;
}

/* The single character after the number is consumed, as P5 requires. */
static int read_number(FILE *stream, int *value) {
    int c = skip_blanks(stream);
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

static int open_pgm(PgmFile *file, const char *path, int max_pixels) {
    file->path = path;
    file->stream = fopen(path, "rb");
    if (!file->stream) {
        perror(path);
        return -1;
    }
    int p = getc(file->stream);
    file->kind = getc(file->stream);
    if (p != 'P' || (file->kind != '2' && file->kind != '5') ||
        read_number(file->stream, &file->width) != 0 ||
        read_number(file->stream, &file->height) != 0 ||
        read_number(file->stream, &file->maximum) != 0 ||
        file->width < 1 || file->height < 1 || file->maximum < 1 || file->maximum > 255) {
        fprintf(stderr, "%s: not an 8-bit grayscale PGM image\n", path);
        fclose(file->stream);
        return -1;
    }
    if (file->width > max_pixels / file->height) {
        fprintf(stderr, "%s: %dx%d is too large, the limit is %d pixels\n",
                path, file->width, file->height, max_pixels);
        fclose(file->stream);
        return -1;
    }
    return 0;
}

/* Returns the next sample, or -1 if it is missing or out of range. */
static int read_sample(PgmFile *file) {
    int value = -1;
    if (file->kind == '5') {
        value = getc(file->stream);
    } else if (read_number(file->stream, &value) != 0) {
        value = -1;
    }
    if (value < 0 || value > file->maximum) {
        fprintf(stderr, "%s: pixel data is truncated or out of range\n", file->path);
        return -1;
    }
    return value;
}

int load_pgm(const char *path, double *pixels, int max_pixels, int *width, int *height) {
    PgmFile file;
    if (open_pgm(&file, path, max_pixels) != 0) {
        return -1;
    }
    *width = file.width;
    *height = file.height;
    int value = 0;
    for (int i = 0; value >= 0 && i < file.width * file.height; i++) {
        value = read_sample(&file);
        pixels[i] = (double)value / file.maximum;
    }
    fclose(file.stream);
    return value < 0 ? -1 : 0;
}

/* Whitespace and comments may follow a text image, and nothing a binary one. */
static int has_more_data(PgmFile *file) {
    int c = file->kind == '2' ? skip_blanks(file->stream) : getc(file->stream);
    return c != EOF;
}

int load_pgm_bytes(const char *path, unsigned char *pixels, int max_pixels,
                   int *width, int *height) {
    PgmFile file;
    if (open_pgm(&file, path, max_pixels) != 0) {
        return -1;
    }
    *width = file.width;
    *height = file.height;
    int status = 0;
    if (file.maximum != 255) {
        fprintf(stderr, "%s: the maximum sample must be 255, not %d\n", path, file.maximum);
        status = -1;
    }
    for (int i = 0; status == 0 && i < file.width * file.height; i++) {
        int value = read_sample(&file);
        pixels[i] = (unsigned char)value;
        status = value < 0 ? -1 : 0;
    }
    if (status == 0 && has_more_data(&file)) {
        fprintf(stderr, "%s: more data follows the image\n", path);
        status = -1;
    }
    fclose(file.stream);
    return status;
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

int save_new_pgm(const char *path, const unsigned char *pixels, int width, int height) {
    char header[40];
    snprintf(header, sizeof(header), "P5\n%d %d\n255\n", width, height);
    return write_new_file(path, header, pixels, (size_t)width * (size_t)height);
}
