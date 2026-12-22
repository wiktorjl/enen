#ifndef INR_FILES_H
#define INR_FILES_H

/* "inr compress" and "inr decompress": your own PGM images to and from
 * model files. argv[1] names the command. Returns an exit status. */
int compress_command(int argc, char **argv);
int decompress_command(int argc, char **argv);

#endif
