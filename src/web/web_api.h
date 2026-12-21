#ifndef WEB_API_H
#define WEB_API_H

/* The browser and native programs use the same C network. */
int web_initialize(const char *training_path, const char *test_path);
void web_cleanup(void);
int web_reset_model(unsigned int seed);
int web_configure_model(int first_hidden_size, int second_hidden_size,
                        unsigned int seed);

/* A batch limits how many examples one call processes. Each example
 * still gets its own forward pass, backward pass, and weight update. */
int web_train_batch(int max_samples, double learning_rate);
int web_train_epoch(double learning_rate);
int web_epochs_trained(void);
int web_epoch_position(void);

/* Results from the held-out test split. */
int web_evaluate(void);
double web_accuracy(void);
double web_loss(void);

/* The network monitor can read live values or the last training snapshot. */
int web_num_layers(void);
int web_layer_size(int layer);
double web_activation(int layer, int node);
double *web_layer_weights(int layer);
double *web_activation_snapshot(void);
int web_activation_count(void);
int web_last_training_label(void);
unsigned int web_activation_version(void);

/* Write 64 normalized pixels into the buffer. Inspection runs one forward
 * pass. Prediction averages nearby drawings and stores class probabilities. */
double *web_input_buffer(void);
int web_inspect_input(void);
int web_predict(void);
double web_probability(int digit);

/* Official datasets and additional drawings share the input buffer. */
int web_training_samples(void);
int web_test_samples(void);
int web_synthetic_samples(void);
int web_clear_synthetic_samples(void);
int web_add_synthetic_sample(int label);
int web_copy_test_sample(int sample_index);
int web_copy_training_sample(int sample_index);
int web_test_label(int sample_index);

/* Save at an epoch boundary. A failed load preserves the current network. */
int web_save_model(const char *path);
int web_load_model(const char *path);

#endif
