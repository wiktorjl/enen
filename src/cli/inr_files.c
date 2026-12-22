#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/inr_files.h"
#include "inr_image.h"
#include "io/model_io.h"
#include "io/pgm.h"
#include "model.h"
#include "report.h"

enum { MAX_DECODE_SIDE = 1024, MAX_EPOCHS = 100000 };

static const char *const COMPRESS_USAGE =
    "Usage: inr compress IMAGE.pgm MODEL [--hidden A,B] [--frequencies F]\n"
    "                    [--bits B] [--epochs N]\n";
static const char *const DECOMPRESS_USAGE =
    "Usage: inr decompress MODEL IMAGE.pgm [--size N]\n";

/* Parse a whole decimal number in [low, high]. 'end' must follow it. */
static int parse_number(const char *text, int low, int high, char end, int *value) {
    char *rest;
    errno = 0;
    long number = strtol(text, &rest, 10);
    if (errno || rest == text || *rest != end || number < low || number > high) {
        return -1;
    }
    *value = (int)number;
    return 0;
}

typedef struct {
    int hidden[2];
    int frequencies;
    int bits;
    int epochs;
} CompressOptions;

/* Read the "--name value" pairs after the two file names. */
static int parse_compress_options(int argc, char **argv, CompressOptions *options) {
    if (argc < 4 || argc % 2 != 0) {
        fputs(COMPRESS_USAGE, stderr);
        return -1;
    }
    for (int i = 4; i < argc; i += 2) {
        const char *option = argv[i];
        const char *value = argv[i + 1];
        int status = -1;
        if (strcmp(option, "--hidden") == 0) {
            const char *comma = strchr(value, ',');
            if (comma && parse_number(value, 1, INR_MAX_HIDDEN, ',', &options->hidden[0]) == 0) {
                status = parse_number(comma + 1, 1, INR_MAX_HIDDEN, '\0', &options->hidden[1]);
            }
        } else if (strcmp(option, "--frequencies") == 0) {
            status = parse_number(value, 0, INR_MAX_FREQUENCIES, '\0', &options->frequencies);
        } else if (strcmp(option, "--bits") == 0) {
            status = parse_number(value, 2, 64, '\0', &options->bits);
            if (!model_valid_bits(options->bits)) {
                status = -1;
            }
        } else if (strcmp(option, "--epochs") == 0) {
            status = parse_number(value, 1, MAX_EPOCHS, '\0', &options->epochs);
        }
        if (status != 0) {
            fprintf(stderr, "Invalid option: %s %s\n%s", option, value, COMPRESS_USAGE);
            return -1;
        }
    }
    return 0;
}

static int load_square_image(const char *path, double *target, int *side) {
    int height = 0;
    if (load_pgm(path, target, INR_MAX_PIXELS, side, &height) != 0) {
        return -1;
    }
    if (*side != height || *side < 2) {
        fprintf(stderr, "%s: the image must be square, from 2x2 to %dx%d\n",
                path, INR_MAX_SIDE, INR_MAX_SIDE);
        return -1;
    }
    return 0;
}

/* Decode the whole image and measure its error. Returns -1 on failure. */
static double decoded_mse(Net *net, const double *target, const int *order, int side) {
    static double image[INR_MAX_PIXELS];
    if (inr_decode(net, image, side) != 0) {
        fprintf(stderr, "The network produced a non-finite brightness.\n");
        return -1.0;
    }
    /* Training shuffles 'order', which does not change a mean over all of it. */
    return inr_mse(image, target, order, side * side);
}

/* Train on every pixel, reporting the error about ten times. */
static int fit_image(Net *net, const double *target, int *order, int side, int epochs) {
    int report_interval = (epochs + 9) / 10;
    for (int epoch = 1; epoch <= epochs; epoch++) {
        inr_train_epoch(net, target, order, side * side, inr_learning_rate(epoch, epochs), side);
        if (epoch % report_interval == 0 || epoch == epochs) {
            double mse = decoded_mse(net, target, order, side);
            if (mse < 0.0) {
                return -1;
            }
            printf("Epoch %d   MSE %.6f\n", epoch, mse);
            fflush(stdout);
        }
    }
    return 0;
}

/* Load the file back to report what someone decompressing it will get. */
static int report_saved_file(const char *path, const double *target, const int *order,
                             int side, int bits) {
    Net *stored = load_net_checked(path, inr_accepts_shape);
    if (!stored) {
        return -1;
    }
    double mse = decoded_mse(stored, target, order, side);
    long bytes = model_file_bytes(stored->layer_sizes, stored->num_layers, bits);
    free_net(stored);
    if (mse < 0.0) {
        return -1;
    }
    int pixels = side * side;
    printf("Saved %s: %ld bytes at %d bits, MSE %.6f\n", path, bytes, bits, mse);
    printf("Compression ratio: %d raw bytes / %ld model bytes = %.2f:1%s\n",
           pixels, bytes, (double)pixels / bytes,
           bytes >= pixels ? " (the model is not smaller than the image)" : "");
    printf("The model does not store the image size. Restore it with:\n"
           "  inr decompress %s restored.pgm --size %d\n", path, side);
    return 0;
}

int compress_command(int argc, char **argv) {
    /* The defaults are the browser's 457-parameter, 8-bit preset. */
    CompressOptions options = {
        .hidden = {16, 12}, .frequencies = 3, .bits = 8, .epochs = INR_EPOCHS};
    static double target[INR_MAX_PIXELS];
    static int order[INR_MAX_PIXELS];
    int side = 0;
    if (parse_compress_options(argc, argv, &options) != 0 ||
        load_square_image(argv[2], target, &side) != 0) {
        return EXIT_FAILURE;
    }
    int pixels = side * side;
    for (int i = 0; i < pixels; i++) {
        order[i] = i;
    }

    Config config = {
        .input_size = inr_input_size(options.frequencies),
        .num_hidden_layers = 2,
        .hidden_layer_sizes = options.hidden,
        .output_size = 1,
    };
    srand(42);
    Net *net = create_net(&config);
    if (!net) {
        return EXIT_FAILURE;
    }
    print_network_shape(net);
    printf("%d pixels / %d parameters\n", pixels, inr_parameter_count(net));

    /* As in the demo, the pixel order does not depend on the network's shape. */
    srand(42);
    int status = fit_image(net, target, order, side, options.epochs);
    if (status == 0) {
        status = save_net_bits(net, argv[3], options.bits);
    }
    free_net(net);
    if (status == 0) {
        status = report_saved_file(argv[3], target, order, side, options.bits);
    }
    return status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int decompress_command(int argc, char **argv) {
    int side = INR_SIDE;
    if (!(argc == 4 || (argc == 6 && strcmp(argv[4], "--size") == 0 &&
                        parse_number(argv[5], 2, MAX_DECODE_SIDE, '\0', &side) == 0))) {
        fputs(DECOMPRESS_USAGE, stderr);
        return EXIT_FAILURE;
    }
    Net *net = load_net_checked(argv[2], inr_accepts_shape);
    if (!net) {
        fprintf(stderr, "Expected a saved image model.\n");
        return EXIT_FAILURE;
    }
    double *image = malloc((size_t)side * (size_t)side * sizeof(*image));
    int status = EXIT_FAILURE;
    if (!image) {
        perror("decompress");
    } else if (inr_decode(net, image, side) != 0) {
        fprintf(stderr, "The network produced a non-finite brightness.\n");
    } else if (save_pgm(argv[3], image, side, side) == 0) {
        printf("Wrote %s (%dx%d)\n", argv[3], side, side);
        status = EXIT_SUCCESS;
    }
    free(image);
    free_net(net);
    return status;
}
