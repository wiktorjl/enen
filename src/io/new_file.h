#ifndef NEW_FILE_H
#define NEW_FILE_H

#include <stddef.h>

/* Create a file from a text header, which may be empty, and raw bytes. An
 * existing file is an error and stays as it is. A failed write leaves no file. */
int write_new_file(const char *path, const char *header, const unsigned char *bytes,
                   size_t length);

#endif
