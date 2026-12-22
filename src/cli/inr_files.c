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

int compress_command(int argc, char **argv) {
    /* The defaults are the browser's 457-parameter, 8-bit preset. */
    int hidden[2] = {16, 12};
    int frequencies = 3;
    int bits = 8;
    int epochs = INR_EPOCHS;

    if (argc < 4 || argc % 2 != 0) {
        fputs(COMPRESS_USAGE, stderr);
        return EXIT_FAILURE;
    }
    for (int i = 4; i < argc; i += 2) {
        const char *option = argv[i];
        const char *value = argv[i + 1];
        int bad = 1;
        if (strcmp(option, "--hidden") == 0) {
            const char *comma = strchr(value, ',');
            bad = !comma || parse_number(value, 1, INR_MAX_HIDDEN, ',', &hidden[0]) ||
                  parse_number(comma + 1, 1, INR_MAX_HIDDEN, '\0', &hidden[1]);
        } else if (strcmp(option, "--frequencies") == 0) {
            bad = parse_number(value, 0, INR_MAX_FREQUENCIES, '\0', &frequencies);
        } else if (strcmp(option, "--bits") == 0) {
            bad = parse_number(value, 2, 64, '\0', &bits) || !model_valid_bits(bits);
        } else if (strcmp(option, "--epochs") == 0) {
            bad = parse_number(value, 1, MAX_EPOCHS, '\0', &epochs);
        }
        if (bad) {
            fprintf(stderr, "Invalid option: %s %s\n%s", option, value, COMPRESS_USAGE);
            return EXIT_FAILURE;
        }
    }

    static double target[INR_MAX_PIXELS];
    static double image[INR_MAX_PIXELS];
    static int order[INR_MAX_PIXELS];
    int side = 0;
    int height = 0;
    if (load_pgm(argv[2], target, INR_MAX_PIXELS, &side, &height) != 0) {
        return EXIT_FAILURE;
    }
    if (side != height || side < 2) {
        fprintf(stderr, "%s: the image must be square, from 2x2 to %dx%d\n",
                argv[2], INR_MAX_SIDE, INR_MAX_SIDE);
        return EXIT_FAILURE;
    }
    int pixels = side * side;
    for (int i = 0; i < pixels; i++) {
        order[i] = i;
    }

    int shape[4] = {inr_input_size(frequencies), hidden[0], hidden[1], 1};
    Config config = {
        .input_size = shape[0],
        .num_hidden_layers = 2,
        .hidden_layer_sizes = &shape[1],
        .output_size = 1,
    };
    srand(42);
    Net *net = create_net(&config);
    if (!net) {
        return EXIT_FAILURE;
    }
    print_network_shape(net);
    printf("%d pixels / %d parameters\n", pixels, inr_parameter_count(net));

    srand(42);
    for (int epoch = 1; epoch <= epochs; epoch++) {
        inr_train_epoch(net, target, order, pixels, inr_learning_rate(epoch, epochs), side);
        if (epoch % ((epochs + 9) / 10) == 0 || epoch == epochs) {
            if (inr_decode(net, image, side) != 0) {
                fprintf(stderr, "The network produced a non-finite brightness.\n");
                free_net(net);
                return EXIT_FAILURE;
            }
            printf("Epoch %d   MSE %.6f\n", epoch, inr_mse(image, target, order, pixels));
            fflush(stdout);
        }
    }

    int saved = save_net_bits(net, argv[3], bits);
    long bytes = model_file_bytes(net->layer_sizes, net->num_layers, bits);
    free_net(net);
    if (saved != 0) {
        return EXIT_FAILURE;
    }

    /* Report what someone decompressing the file will actually get. */
    Net *stored = load_net_checked(argv[3], inr_accepts_shape);
    if (!stored || inr_decode(stored, image, side) != 0) {
        free_net(stored);
        return EXIT_FAILURE;
    }
    free_net(stored);
    /* Training shuffled 'order', which does not change a mean over all of it. */
    printf("Saved %s: %ld bytes at %d bits, MSE %.6f\n",
           argv[3], bytes, bits, inr_mse(image, target, order, pixels));
    printf("Compression ratio: %d raw bytes / %ld model bytes = %.2f:1%s\n",
           pixels, bytes, (double)pixels / bytes,
           bytes >= pixels ? " (the model is not smaller than the image)" : "");
    printf("The model does not store the image size. Restore it with:\n"
           "  inr decompress %s restored.pgm --size %d\n", argv[3], side);
    return EXIT_SUCCESS;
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
