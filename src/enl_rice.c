#include "enl_rice.h"

/* Eight zero bits announce a residual written out in full. */
enum { ESCAPE_ZEROS = 8, ESCAPE_LENGTH = ESCAPE_ZEROS + 8 };

/* Pixels wrap around at 256, so a residual never needs to leave -128...127.
 * Fold 0, -1, 1, -2, 2 into 0, 1, 2, 3, 4 to put small ones of either sign
 * first. */
static int fold(int pixel, int prediction) {
    int residual = (uint8_t)(pixel - prediction);
    if (residual >= 128) {
        residual -= 256;
    }
    return residual < 0 ? -2 * residual - 1 : 2 * residual;
}

static int unfold(int folded) {
    return folded % 2 ? -(folded + 1) / 2 : folded / 2;
}

int rice_length(int pixel, int prediction, int k) {
    int zeros = fold(pixel, prediction) >> k;
    return zeros < ESCAPE_ZEROS ? zeros + 1 + k : ESCAPE_LENGTH;
}

static void write_bits(BitWriter *writer, int value, int count) {
    while (count-- > 0) {
        if (value >> count & 1) {
            writer->bytes[writer->bit / 8] |= (uint8_t)(0x80 >> writer->bit % 8);
        }
        writer->bit++;
    }
}

static int read_bits(BitReader *reader, int count) {
    int value = 0;
    while (count-- > 0) {
        size_t byte = reader->bit / 8;
        int bit = byte < reader->length ? reader->bytes[byte] >> (7 - reader->bit % 8) & 1 : 0;
        value = 2 * value + bit;
        reader->bit++;
    }
    return value;
}

void rice_write(BitWriter *writer, int pixel, int prediction, int k) {
    int folded = fold(pixel, prediction);
    int zeros = folded >> k;
    if (zeros < ESCAPE_ZEROS) {
        write_bits(writer, 1, zeros + 1);  /* the zeros, then a one */
        write_bits(writer, folded & ((1 << k) - 1), k);
    } else {
        write_bits(writer, folded, ESCAPE_LENGTH);  /* folded fits in the last eight */
    }
}

int rice_read(BitReader *reader, int prediction, int k) {
    int zeros = 0;
    while (zeros < ESCAPE_ZEROS && read_bits(reader, 1) == 0) {
        zeros++;
    }
    int in_full = zeros == ESCAPE_ZEROS;
    int folded = in_full ? read_bits(reader, 8) : zeros << k | read_bits(reader, k);
    if (folded > 255 || (in_full && folded >> k < ESCAPE_ZEROS)) {
        return -1;
    }
    return (uint8_t)(prediction + unfold(folded));
}

int rice_at_end(const BitReader *reader) {
    BitReader rest = *reader;
    int padding = (int)(7 - (reader->bit + 7) % 8);
    return (reader->bit + 7) / 8 == reader->length && read_bits(&rest, padding) == 0;
}
