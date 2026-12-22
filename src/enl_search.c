#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "enl_search.h"

enum {
    PAIRS = ENL_RULES * (ENL_RULES - 1) / 2,
    TRAINED_PAIRS = 8,  /* A shortcut: the best network may belong to another pair. */
    STARTS = 4,
    SWEEPS = 4,
    GRID_SIDE = 2 * ENL_GRID_LIMIT + 1,
};

/* What each rule would cost at each pixel. Predictions use the pixels
 * themselves, whichever rule wrote them, so one table serves every way of
 * choosing between rules. That is what makes the search affordable. */
typedef struct {
    int side;
    int count;
    uint8_t bits[ENL_RULES][ENL_MAX_PIXELS];
    uint8_t nearby_bits[ENL_RULES][ENL_MAX_PIXELS];  /* left pixel plus upper pixel */
    uint8_t feature[ENL_FEATURES][ENL_MAX_PIXELS];
} Costs;

/* The best way found to use one mode. */
typedef struct {
    EnlCoding coding;
    int payload_bits;
} Candidate;

/* Rules a and b once the neighbors have voted. The payload takes 'bits' if
 * rule a gets every pixel still open. Giving pixel i to b instead adds
 * extra[i], which is negative where b is cheaper and 0 where the vote was
 * decisive. */
typedef struct {
    int a;
    int b;
    int bits;
    int lowest_bits;  /* if every open pixel got its cheaper rule */
    int8_t extra[ENL_MAX_PIXELS];
} OpenChoices;

typedef struct {
    int a;
    int b;
    int lowest_bits;
} Pair;

/* The open pixels that share one position on the network's grid. */
typedef struct {
    int x;
    int y;
    int extra;
} Spot;

static void measure_costs(Costs *costs, const uint8_t *pixels, int side) {
    costs->side = side;
    costs->count = side * side;
    for (int i = 0; i < costs->count; i++) {
        int x = i % side;
        int y = i / side;
        for (int rule = 0; rule < ENL_RULES; rule++) {
            uint8_t *bits = costs->bits[rule];
            bits[i] = (uint8_t)enl_rule_bits(pixels, side, x, y, rule);
            costs->nearby_bits[rule][i] =
                (uint8_t)((x > 0 ? bits[i - 1] : 0) + (y > 0 ? bits[i - side] : 0));
        }
        for (int feature = 0; feature < ENL_FEATURES; feature++) {
            costs->feature[feature][i] = (uint8_t)enl_feature(pixels, side, x, y, feature);
        }
    }
}

static int file_bytes(EnlMode mode, int payload_bits) {
    return enl_fixed_bytes(mode) + (payload_bits + 7) / 8;
}

static void keep_smaller(Candidate *best, int payload_bits, int a, int b, int feature,
                         int threshold) {
    if (payload_bits < best->payload_bits) {
        best->payload_bits = payload_bits;
        best->coding.rules[0] = (uint8_t)a;
        best->coding.rules[1] = (uint8_t)b;
        best->coding.feature = (uint8_t)feature;
        best->coding.threshold = (uint8_t)threshold;
    }
}

static void try_one_rule(const Costs *costs, Candidate *best) {
    for (int rule = 0; rule < ENL_RULES; rule++) {
        int bits = 0;
        for (int i = 0; i < costs->count; i++) {
            bits += costs->bits[rule][i];
        }
        keep_smaller(best, bits, rule, 0, 0, 0);
    }
}

/* Settle what the mode leaves to the neighbors. */
static void open_choices(const Costs *costs, EnlMode mode, int a, int b, OpenChoices *open) {
    const EnlModeInfo *info = &enl_modes[mode];
    *open = (OpenChoices){.a = a, .b = b};
    for (int i = 0; i < costs->count; i++) {
        int bits = costs->bits[a][i];
        int extra = costs->bits[b][i] - bits;
        int saved = info->vote ? costs->nearby_bits[a][i] - costs->nearby_bits[b][i] : 0;
        if (saved > info->close) {
            bits += extra;
        }
        if (saved > info->close || saved < -info->close) {
            extra = 0;
        }
        open->bits += bits;
        open->lowest_bits += bits + (extra < 0 ? extra : 0);
        open->extra[i] = (int8_t)extra;
    }
}

/* A tied vote goes to rule A, so try both rules in that role. */
static void try_local(const Costs *costs, const OpenChoices *open, Candidate *best) {
    int extra = 0;
    for (int i = 0; i < costs->count; i++) {
        extra += open->extra[i];
    }
    keep_smaller(best, open->bits, open->a, open->b, 0, 0);
    keep_smaller(best, open->bits + extra, open->b, open->a, 0, 0);
}

static void try_thresholds(const Costs *costs, const OpenChoices *open, Candidate *best) {
    for (int feature = 0; feature < ENL_FEATURES; feature++) {
        int extra[256] = {0};  /* the sum over all pixels with each feature value */
        int above = 0;
        for (int i = 0; i < costs->count; i++) {
            extra[costs->feature[feature][i]] += open->extra[i];
            above += open->extra[i];
        }
        int below = 0;
        for (int threshold = 0; threshold < 256; threshold++) {
            above -= extra[threshold];
            below += extra[threshold];
            keep_smaller(best, open->bits + above, open->a, open->b, feature, threshold);
            keep_smaller(best, open->bits + below, open->b, open->a, feature, threshold);
        }
    }
}

/* Pixels at one grid position all get the same answer from the network, so
 * only their total matters, and a total of zero does not. */
static int collect_spots(const Costs *costs, const OpenChoices *open, Spot *spots) {
    int extra[GRID_SIDE * GRID_SIDE] = {0};
    for (int i = 0; i < costs->count; i++) {
        int x = enl_grid(i % costs->side, costs->side) + ENL_GRID_LIMIT;
        int y = enl_grid(i / costs->side, costs->side) + ENL_GRID_LIMIT;
        extra[y * GRID_SIDE + x] += open->extra[i];
    }
    int count = 0;
    for (int i = 0; i < GRID_SIDE * GRID_SIDE; i++) {
        if (extra[i] != 0) {
            spots[count++] = (Spot){.x = i % GRID_SIDE - ENL_GRID_LIMIT,
                                    .y = i / GRID_SIDE - ENL_GRID_LIMIT,
                                    .extra = extra[i]};
        }
    }
    return count;
}

/* Begin with rule B outside, or inside, a shape in the middle of the image.
 * Four units pointing along the axes add up to |x| + |y|, a diamond. Turned by
 * 45 degrees they make a square. */
static void start_network(int8_t *network, int start) {
    static const int8_t directions[2][4][2] = {
        {{1, 0}, {-1, 0}, {0, 1}, {0, -1}},
        {{1, 1}, {-1, -1}, {1, -1}, {-1, 1}},
    };
    int sign = start < 2 ? 1 : -1;
    for (int unit = 0; unit < 4; unit++) {
        network[4 * unit] = directions[start % 2][unit][0];
        network[4 * unit + 1] = directions[start % 2][unit][1];
        network[4 * unit + 2] = 0;
        network[4 * unit + 3] = (int8_t)(4 * sign);
    }
    network[ENL_WEIGHTS - 1] = (int8_t)-sign;
}

/* The loss, in the unit the file is made of: bits added by choosing rule b. */
static int added_bits(const int8_t *network, const Spot *spots, int count) {
    int bits = 0;
    for (int i = 0; i < count; i++) {
        if (enl_network_score(network, spots[i].x, spots[i].y) > 0) {
            bits += spots[i].extra;
        }
    }
    return bits;
}

/* This loss moves in whole bits, so it has no gradient to follow. Instead try
 * all 16 values of one weight at a time and keep what helps. The weights are
 * the integers the file stores, so no accuracy is lost to rounding later. */
static int improve_network(int8_t *network, const Spot *spots, int count) {
    int best = added_bits(network, spots, count);
    for (int sweep = 0; sweep < SWEEPS; sweep++) {
        int previous = best;
        for (int weight = 0; weight < ENL_WEIGHTS; weight++) {
            int8_t kept = network[weight];
            for (int value = -8; value <= 7; value++) {
                network[weight] = (int8_t)value;
                int bits = added_bits(network, spots, count);
                if (bits < best) {
                    best = bits;
                    kept = (int8_t)value;
                }
            }
            network[weight] = kept;
        }
        if (best == previous) {
            break;
        }
    }
    return best;
}

static Pair *most_promising(Pair *pairs) {
    Pair *best = pairs;
    for (Pair *pair = pairs; pair < pairs + PAIRS; pair++) {
        if (pair->lowest_bits < best->lowest_bits) {
            best = pair;
        }
    }
    return best;
}

/* Train networks for the most promising pairs. Stop as soon as even a perfect
 * one could not make a file smaller than 'limit'. */
static void try_networks(const Costs *costs, Pair *pairs, int limit, Candidate *best) {
    EnlMode mode = best->coding.mode;
    for (int trained = 0; trained < TRAINED_PAIRS; trained++) {
        Pair *pair = most_promising(pairs);
        if (file_bytes(mode, pair->lowest_bits) >= limit) {
            return;
        }
        OpenChoices open;
        open_choices(costs, mode, pair->a, pair->b, &open);
        Spot spots[GRID_SIDE * GRID_SIDE];
        int count = collect_spots(costs, &open, spots);
        for (int start = 0; start < STARTS; start++) {
            Candidate trial = {
                .coding = {.mode = mode, .rules = {(uint8_t)open.a, (uint8_t)open.b}}};
            start_network(trial.coding.network, start);
            trial.payload_bits = open.bits + improve_network(trial.coding.network, spots, count);
            if (file_bytes(mode, trial.payload_bits) < limit) {
                limit = file_bytes(mode, trial.payload_bits);
                *best = trial;
            }
        }
        pair->lowest_bits = INT_MAX;  /* done with this one */
    }
}

/* Write one mode's file, and keep it if it is the smallest so far. */
static int write_candidate(const uint8_t *pixels, int side, const EnlCoding *coding,
                           EnlResult *result) {
    uint8_t stream[ENL_MAX_BYTES];
    int length = enl_write(pixels, side, coding, stream);
    if (length < 0) {
        fprintf(stderr, "zlib could not compress the image\n");
        return -1;
    }
    /* Never trust a lossless file that has not been read back. */
    uint8_t decoded[ENL_MAX_PIXELS];
    if (enl_read(stream, (size_t)length, decoded) != side ||
        memcmp(decoded, pixels, (size_t)(side * side)) != 0) {
        fprintf(stderr, "Internal error: mode %d does not restore the image\n", coding->mode);
        return -1;
    }
    result->bytes[coding->mode] = length;
    if (result->length == 0 || length < result->length) {
        result->mode = coding->mode;
        result->length = length;
        memcpy(result->stream, stream, sizeof(stream));
    }
    return 0;
}

/* Find the best use of each mode that switches between rules without a
 * network. On the way, note how well a perfect network would do. */
static void try_pairs(const Costs *costs, Candidate *best, Pair *network_pairs,
                      Pair *hybrid_pairs) {
    int count = 0;
    for (int a = 0; a < ENL_RULES; a++) {
        for (int b = a + 1; b < ENL_RULES; b++) {
            OpenChoices open;
            open_choices(costs, ENL_LOCAL, a, b, &open);
            try_local(costs, &open, &best[ENL_LOCAL]);
            /* A network faces the same open pixels as a threshold. */
            open_choices(costs, ENL_THRESHOLD, a, b, &open);
            try_thresholds(costs, &open, &best[ENL_THRESHOLD]);
            network_pairs[count] = (Pair){a, b, open.lowest_bits};
            open_choices(costs, ENL_LOCAL_THRESHOLD, a, b, &open);
            try_thresholds(costs, &open, &best[ENL_LOCAL_THRESHOLD]);
            hybrid_pairs[count] = (Pair){a, b, open.lowest_bits};
            count++;
        }
    }
}

int enl_search(const uint8_t *pixels, int side, int always_train, EnlResult *result) {
    Costs *costs = malloc(sizeof(*costs));
    if (!costs) {
        perror("Failed to allocate the cost table");
        return -1;
    }
    measure_costs(costs, pixels, side);

    Candidate best[ENL_MODES];
    for (int mode = 0; mode < ENL_MODES; mode++) {
        best[mode] = (Candidate){.coding = {.mode = (EnlMode)mode}, .payload_bits = INT_MAX};
    }
    Pair network_pairs[PAIRS];
    Pair hybrid_pairs[PAIRS];
    try_one_rule(costs, &best[ENL_ONE_RULE]);
    try_pairs(costs, best, network_pairs, hybrid_pairs);

    *result = (EnlResult){0};
    int status = 0;
    for (int mode = 0; status == 0 && mode < ENL_MODES; mode++) {
        if (enl_modes[mode].network) {
            Pair *pairs = enl_modes[mode].vote ? hybrid_pairs : network_pairs;
            result->bound[mode] = file_bytes((EnlMode)mode, most_promising(pairs)->lowest_bits);
            try_networks(costs, pairs, always_train ? INT_MAX : result->length, &best[mode]);
            if (best[mode].payload_bits == INT_MAX) {
                continue;  /* No network can win, or the ones tried did not. */
            }
        }
        status = write_candidate(pixels, side, &best[mode].coding, result);
    }
    free(costs);
    return status;
}
