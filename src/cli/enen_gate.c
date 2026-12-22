#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/enl_experiment.h"
#include "enl_search.h"
#include "io/new_file.h"
#include "io/pgm.h"

static const char *const USAGE =
    "Usage: enen_gate compress IMAGE.pgm FILE.enl     write the smallest file\n"
    "       enen_gate decompress FILE.enl IMAGE.pgm   restore every pixel\n"
    "       enen_gate probe IMAGE.pgm FILE.enl        compress, and show every mode's size\n"
    "       enen_gate draw IMAGE FILE.pgm [SEED]      save a built-in image to try this on\n"
    "       enen_gate bench [SEED [IMAGE]]            compare the modes on built-in images\n"
    "       enen_gate test                            check the codec on this machine\n"
    "\n"
    "Images are square 8-bit grayscale PGM files, from 2x2 to 64x64. Existing files\n"
    "are never replaced. 'encode' and 'decode' are other names for the first two.\n";

static const char *const DEFAULT_SEED = "42";

static int load_image(const char *path, uint8_t *pixels, int *side) {
    int height = 0;
    if (load_pgm_bytes(path, pixels, ENL_MAX_PIXELS, side, &height) != 0) {
        return -1;
    }
    if (*side != height || *side < ENL_MIN_SIDE) {
        fprintf(stderr, "%s: the image is %dx%d, but it must be square, from %dx%d to %dx%d\n",
                path, *side, height, ENL_MIN_SIDE, ENL_MIN_SIDE, ENL_MAX_SIDE, ENL_MAX_SIDE);
        return -1;
    }
    return 0;
}

static void print_modes(const EnlResult *result) {
    printf("Mode                    Bytes\n");
    for (int mode = 0; mode < ENL_MODES; mode++) {
        printf("%d  %-18s%8d", mode, enl_modes[mode].name, result->bytes[mode]);
        if (enl_modes[mode].network) {
            printf("   (at best %d)", result->bound[mode]);
        }
        putchar('\n');
    }
}

static int compress(const char *image_path, const char *file_path, int probe) {
    uint8_t pixels[ENL_MAX_PIXELS];
    int side = 0;
    EnlResult result;
    if (load_image(image_path, pixels, &side) != 0 ||
        enl_search(pixels, side, probe, &result) != 0) {
        return EXIT_FAILURE;
    }
    if (probe) {
        print_modes(&result);
    }
    if (write_new_file(file_path, "", result.stream, (size_t)result.length) != 0) {
        return EXIT_FAILURE;
    }
    int raw_bytes = side * side;
    printf("Saved %s: %d bytes, mode %d (%s)\n",
           file_path, result.length, result.mode, enl_modes[result.mode].name);
    printf("Compression ratio: %d raw bytes / %d file bytes = %.2f:1%s\n",
           raw_bytes, result.length, (double)raw_bytes / result.length,
           result.length >= raw_bytes ? " (the file is not smaller than the pixels)" : "");
    return EXIT_SUCCESS;
}

static int decompress(const char *file_path, const char *image_path) {
    FILE *file = fopen(file_path, "rb");
    if (!file) {
        perror(file_path);
        return EXIT_FAILURE;
    }
    uint8_t stream[ENL_MAX_BYTES + 1];  /* A file that fills this is too long. */
    size_t length = fread(stream, 1, sizeof(stream), file);
    int failed = ferror(file);
    fclose(file);
    if (failed) {
        fprintf(stderr, "%s: cannot be read\n", file_path);
        return EXIT_FAILURE;
    }
    uint8_t pixels[ENL_MAX_PIXELS];
    int side = enl_read(stream, length, pixels);
    if (side < 0) {
        fprintf(stderr, "%s: damaged, or not an ENL1 file\n", file_path);
        return EXIT_FAILURE;
    }
    if (save_new_pgm(image_path, pixels, side, side) != 0) {
        return EXIT_FAILURE;
    }
    printf("Wrote %s (%dx%d)\n", image_path, side, side);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
    const char *command = argc > 1 ? argv[1] : "";
    if (argc == 4 && (strcmp(command, "compress") == 0 || strcmp(command, "encode") == 0)) {
        return compress(argv[2], argv[3], 0);
    }
    if (argc == 4 && strcmp(command, "probe") == 0) {
        return compress(argv[2], argv[3], 1);
    }
    if (argc == 4 && (strcmp(command, "decompress") == 0 || strcmp(command, "decode") == 0)) {
        return decompress(argv[2], argv[3]);
    }
    if ((argc == 4 || argc == 5) && strcmp(command, "draw") == 0) {
        return enl_draw(argv[2], argv[3], argc > 4 ? argv[4] : DEFAULT_SEED);
    }
    if (argc >= 2 && argc <= 4 && strcmp(command, "bench") == 0) {
        return enl_benchmark(argc > 2 ? argv[2] : DEFAULT_SEED, argc > 3 ? argv[3] : NULL);
    }
    if (argc == 2 && strcmp(command, "test") == 0) {
        return enl_self_test();
    }
    if (strcmp(command, "--help") == 0 || strcmp(command, "-h") == 0) {
        fputs(USAGE, stdout);
        return EXIT_SUCCESS;
    }
    fputs(USAGE, stderr);
    return EXIT_FAILURE;
}
