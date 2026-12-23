#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

#include "io/atomic_file.h"
#include "io/new_file.h"

/* A temporary file is private to its owner. Give it the permissions of any
 * other new file. If that fails it stays private, which is no reason to lose it. */
static void use_normal_permissions(FILE *stream) {
    mode_t mask = umask(0);  /* The mask can only be read by setting it. */
    umask(mask);
    fchmod(fileno(stream), 0666 & ~mask);
}

/* Give the finished file its name, unless that is taken. rename() alone would
 * replace an existing file. */
static int publish(const char *temporary_path, const char *path) {
    if (link(temporary_path, path) == 0) {
        return 0;
    }
    if (errno == EEXIST) {
        return -1;
    }
    /* Some file systems, such as FAT, have no links. Claim the name with an
     * empty file, and replace that at once. */
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (descriptor < 0) {
        return -1;
    }
    close(descriptor);
    if (rename(temporary_path, path) != 0) {
        int saved_errno = errno;
        remove(path);
        errno = saved_errno;
        return -1;
    }
    return 0;
}

int write_new_file(const char *path, const char *header, const unsigned char *bytes,
                   size_t length) {
    AtomicFile file;
    if (open_atomic_file(&file, path) != 0) {
        perror(path);
        return -1;
    }
    use_normal_permissions(file.stream);
    int written = fputs(header, file.stream) != EOF &&
                  fwrite(bytes, 1, length, file.stream) == length;
    /* Closing flushes buffered bytes, so a full disk may only show up here. */
    int closed = fclose(file.stream) == 0;
    file.stream = NULL;
    int status = written && closed ? publish(file.temporary_path, path) : -1;
    if (status != 0) {
        perror(path);
    }
    discard_atomic_file(&file);  /* only the temporary name */
    return status;
}
