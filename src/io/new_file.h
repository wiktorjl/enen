#ifndef NEW_FILE_H
#define NEW_FILE_H

#include <stddef.h>

/* Create a file from a text header, which may be empty, and raw bytes. An
 * existing file is an error and stays as it is. The name appears only once the
 * file is complete, so an interrupted write does not get in the way of the next
 * one. It can leave a temporary file, which has ".tmp." in its name. */
int write_new_file(const char *path, const char *header, const unsigned char *bytes,
                   size_t length);

#endif
