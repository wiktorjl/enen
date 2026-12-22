#include <stdio.h>

#include "io/new_file.h"

int write_new_file(const char *path, const char *header, const unsigned char *bytes,
                   size_t length) {
    /* "x" checks for an existing file and creates the new one in one step. */
    FILE *file = fopen(path, "wbx");
    if (!file) {
        perror(path);
        return -1;
    }
    int written = fputs(header, file) != EOF && fwrite(bytes, 1, length, file) == length;
    /* Closing flushes buffered bytes, so a full disk may only show up here. */
    if (fclose(file) != 0 || !written) {
        perror(path);
        remove(path);
        return -1;
    }
    return 0;
}
