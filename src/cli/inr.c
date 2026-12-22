#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cli/inr_files.h"
#include "inr_image.h"
#include "io/model_io.h"
#include "model.h"
#include "report.h"
#include "training.h"

/* Negative brightness marks a held-out pixel. */
static void render(const double *image) {
    static const char *const shades[] = {"  ", "░░", "▒▒", "▓▓", "██"};
    for (int i = 0; i < INR_PIXELS; i++) {
        fputs(image[i] < 0.0 ? "··" : shades[lround(4.0 * image[i])], stdout);
        if (i % INR_SIDE == INR_SIDE - 1) {
            putchar('\n');
        }
    }
}

static int decode(Net *net, double *image) {
    if (inr_decode(net, image, INR_SIDE) != 0) {
        fprintf(stderr, "The network produced a non-finite brightness.\n");
        return -1;
    }
    return 0;
}

static int compress(Net *net, int held_out_count, const char *path) {
    int parameters = inr_parameter_count(net);
    print_network_shape(net);
    printf("%d pixels / %d parameters (weights + biases) = %.2f pixels per parameter\n",
           INR_PIXELS, parameters, (double)INR_PIXELS / parameters);
    if (parameters >= INR_PIXELS) {
        fprintf(stderr, "The network exceeds the compression budget.\n");
        return -1;
    }

    double target[INR_PIXELS];
    int order[INR_PIXELS];
    for (int i = 0; i < INR_PIXELS; i++) {
        target[i] = inr_heart(i % INR_SIDE, i / INR_SIDE, INR_SIDE);
        order[i] = i;
    }
    printf("\nOriginal %dx%d grayscale heart\n", INR_SIDE, INR_SIDE);
    render(target);

    /* Reset the seed after initialization so both shapes see the same
     * coordinates in the same order. Only the first 'samples' enter SGD. */
    srand(42);
    int samples = INR_PIXELS - held_out_count;
    double image[INR_PIXELS];
    if (held_out_count) {
        shuffle_training_order(order, INR_PIXELS);
        memcpy(image, target, sizeof(image));
        for (int j = samples; j < INR_PIXELS; j++) {
            image[order[j]] = -1.0;
        }
        printf("\nTraining on %d pixels, holding out %d (30%%, marked ··)\n",
               samples, held_out_count);
        render(image);
    }

    for (int epoch = 0; epoch <= INR_EPOCHS; epoch++) {
        if (epoch > 0) {
            inr_train_epoch(net, target, order, samples, inr_learning_rate(epoch, INR_EPOCHS), INR_SIDE);
        }
        if (epoch != 0 && epoch != 200 && epoch != 1000 && epoch != INR_EPOCHS) {
            continue;
        }
        if (decode(net, image) != 0) {
            return -1;
        }
        printf("\nEpoch %d   MSE %.6f", epoch, inr_mse(image, target, order, INR_PIXELS));
        if (held_out_count) {
            printf("   held-out MSE %.6f", inr_mse(image, target, order + samples, held_out_count));
        }
        putchar('\n');
        render(image);
    }

    if (save_net(net, path) != 0) {
        return -1;
    }
    struct stat file;
    if (stat(path, &file) != 0) {
        perror(path);
        return -1;
    }
    printf("\nSaved %s (%ld bytes including header)\n", path, (long)file.st_size);
    printf("Compression ratio: %d raw bytes / %ld model bytes = %.2f:1\n",
           INR_PIXELS, (long)file.st_size, (double)INR_PIXELS / file.st_size);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "compress") == 0) {
        return compress_command(argc, argv);
    }
    if (argc > 1 && strcmp(argv[1], "decompress") == 0) {
        return decompress_command(argc, argv);
    }
    if (argc == 3 && strcmp(argv[1], "--load") == 0) {
        Net *net = load_net_checked(argv[2], inr_accepts_shape);
        if (!net) {
            fprintf(stderr, "Expected a saved image model.\n");
            return EXIT_FAILURE;
        }
        double image[INR_PIXELS];
        int status = decode(net, image);
        free_net(net);
        if (status != 0) {
            return EXIT_FAILURE;
        }
        printf("Decoded %dx%d from %s\n", INR_SIDE, INR_SIDE, argv[2]);
        render(image);
        return EXIT_SUCCESS;
    }

    int *shape = inr_raw_shape;
    int held_out_count = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--positional") == 0) {
            shape = inr_positional_shape;
        } else if (strcmp(argv[i], "--missing") == 0) {
            held_out_count = (int)lround(0.30 * INR_PIXELS);
        } else {
            fprintf(stderr,
                    "Usage: %s [--positional] [--missing] | --load MODEL\n"
                    "       %s compress IMAGE.pgm MODEL [options]\n"
                    "       %s decompress MODEL IMAGE.pgm [--size N]\n",
                    argv[0], argv[0], argv[0]);
            return EXIT_FAILURE;
        }
    }

    Config config = {
        .input_size = shape[0],
        .num_hidden_layers = 2,
        .hidden_layer_sizes = &shape[1],
        .output_size = shape[3],
    };
    srand(42);
    Net *net = create_net(&config);
    if (!net) {
        return EXIT_FAILURE;
    }
    char path[64];
    snprintf(path, sizeof(path), "models/heart%s%s.model",
             shape == inr_positional_shape ? "-positional" : "", held_out_count ? "-missing" : "");
    int status = compress(net, held_out_count, path);
    free_net(net);
    return status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
