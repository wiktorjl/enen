CC ?= gcc
EMCC ?= emcc
NODE ?= node
CPPFLAGS := -Isrc
CFLAGS ?= -O2 -g
CFLAGS += -std=c11 -Wall -Wextra -Wpedantic
LDLIBS := -lm

BUILD_DIR := build
MODEL_DIR := models
CORE_SOURCES := src/nn.c src/model.c src/training.c src/evaluation.c
SHARED_SOURCES := $(CORE_SOURCES) src/io/dataset.c src/io/model_io.c src/io/atomic_file.c
NATIVE_OBJECTS := $(SHARED_SOURCES:src/%.c=$(BUILD_DIR)/%.o) $(BUILD_DIR)/io/config.o
WEB_SOURCES := src/web/web_api.c src/web/digit_inference.c $(SHARED_SOURCES)
WEB_OBJECTS := $(WEB_SOURCES:src/%.c=$(BUILD_DIR)/%.o)
PROGRAMS := digits accuracy gym convert_optdigits inr enen_gate
ENL_OBJECTS := $(BUILD_DIR)/enl.o $(BUILD_DIR)/enl_rice.o $(BUILD_DIR)/enl_search.o
WEB_MODULE := webapp/enen.js
WEB_WASM := webapp/enen.wasm
INR_WEB_SOURCES := src/web/inr_api.c src/inr_image.c src/nn.c src/model.c src/training.c \
	src/io/model_io.c src/io/atomic_file.c
INR_WEB_MODULE := webapp/inr.js
INR_WEB_WASM := webapp/inr.wasm
INR_WEB_EXPORTS := '["_inr_web_start","_inr_web_train","_inr_web_save","_inr_web_cleanup","_inr_web_set_custom_pixel","_inr_web_use_custom_image","_inr_web_side","_inr_web_max_side","_inr_web_max_frequencies","_inr_web_max_hidden","_inr_web_total_epochs","_inr_web_epoch","_inr_web_training_samples","_inr_web_num_layers","_inr_web_parameters","_inr_web_has_file","_inr_web_layer_size","_inr_web_file_bytes","_inr_web_target","_inr_web_is_held_out","_inr_web_pixel","_inr_web_mse","_inr_web_file_difference","_inr_web_predict"]'
WEB_SCRIPTS := webapp/app.js $(wildcard webapp/js/*.js)
WEB_SOURCE_ASSET := webapp/assets/nn.c
WEB_EXPORTS := '["_web_initialize","_web_reset_model","_web_configure_model","_web_save_model","_web_load_model","_web_train_batch","_web_train_epoch","_web_evaluate","_web_accuracy","_web_loss","_web_training_samples","_web_test_samples","_web_epochs_trained","_web_epoch_position","_web_synthetic_samples","_web_num_layers","_web_layer_size","_web_activation","_web_layer_weights","_web_activation_snapshot","_web_activation_count","_web_last_training_label","_web_activation_version","_web_input_buffer","_web_inspect_input","_web_predict","_web_probability","_web_clear_synthetic_samples","_web_add_synthetic_sample","_web_copy_test_sample","_web_copy_training_sample","_web_test_label","_web_cleanup"]'

.PHONY: all check web web-check browser-check check-js clean inr-demo $(PROGRAMS)

all: $(addprefix $(BUILD_DIR)/,$(PROGRAMS)) | $(MODEL_DIR)

$(PROGRAMS): %: $(BUILD_DIR)/%

$(BUILD_DIR) $(MODEL_DIR):
	mkdir -p $@

$(BUILD_DIR)/digits: $(BUILD_DIR)/cli/train_digits.o $(BUILD_DIR)/cli/report.o $(NATIVE_OBJECTS) | $(MODEL_DIR)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/inr: $(BUILD_DIR)/cli/inr.o $(BUILD_DIR)/inr_image.o $(BUILD_DIR)/cli/inr_files.o \
		$(BUILD_DIR)/io/pgm.o $(BUILD_DIR)/io/new_file.o $(BUILD_DIR)/cli/report.o \
		$(NATIVE_OBJECTS) | $(MODEL_DIR)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

inr-demo: $(BUILD_DIR)/inr
	./$< $(INR_FLAGS)

$(BUILD_DIR)/enen_gate: $(BUILD_DIR)/cli/enen_gate.o $(BUILD_DIR)/cli/enl_experiment.o \
		$(ENL_OBJECTS) $(BUILD_DIR)/io/pgm.o $(BUILD_DIR)/io/new_file.o \
		$(BUILD_DIR)/io/atomic_file.o $(BUILD_DIR)/inr_image.o $(BUILD_DIR)/training.o $(BUILD_DIR)/nn.o
	$(CC) $(CFLAGS) $^ -lz $(LDLIBS) -o $@

$(BUILD_DIR)/accuracy: $(BUILD_DIR)/cli/measure_accuracy.o $(BUILD_DIR)/cli/report.o $(NATIVE_OBJECTS)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/gym: $(BUILD_DIR)/cli/tune_hyperparameters.o $(NATIVE_OBJECTS)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/convert_optdigits: $(BUILD_DIR)/cli/convert_optdigits.o $(BUILD_DIR)/io/atomic_file.o
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/test_core: $(BUILD_DIR)/test_core.o $(NATIVE_OBJECTS)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/test_gradients: $(BUILD_DIR)/test_gradients.o $(BUILD_DIR)/nn.o $(BUILD_DIR)/model.o
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/test_enl: $(BUILD_DIR)/test_enl.o $(ENL_OBJECTS) $(BUILD_DIR)/inr_image.o \
		$(BUILD_DIR)/training.o $(BUILD_DIR)/nn.o
	$(CC) $(CFLAGS) $^ -lz $(LDLIBS) -o $@

$(BUILD_DIR)/test_web_api: $(BUILD_DIR)/test_web_api.o $(WEB_OBJECTS)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

web: $(WEB_MODULE) $(WEB_WASM) $(WEB_SOURCE_ASSET) $(INR_WEB_MODULE) $(INR_WEB_WASM)

check-js:
	@for script in $(WEB_SCRIPTS); do $(NODE) --check "$$script" || exit 1; done
	! grep -Eq 'class NeuralNetwork|trainOne|fromCModel' $(WEB_SCRIPTS)

web-check: check-js
	$(MAKE) --always-make web
	$(NODE) --check $(WEB_MODULE)
	$(NODE) --check $(INR_WEB_MODULE)
	$(NODE) tests/test_wasm.mjs
	$(NODE) tests/test_inr_wasm.mjs
	cmp src/nn.c $(WEB_SOURCE_ASSET)
	cmp datasets/optdigits.tra webapp/assets/optdigits.tra
	cmp datasets/optdigits.tes webapp/assets/optdigits.tes

browser-check: check-js
	$(NODE) tests/test_browser.mjs

# Emscripten writes both artifacts together. Keeping one primary target also
# works with GNU Make before grouped targets were introduced in version 4.3.
$(WEB_MODULE): $(WEB_SOURCES) $(WEB_SOURCES:.c=.h) src/io/config.h src/model_internal.h Makefile
	$(EMCC) $(CPPFLAGS) -O3 -std=c11 $(WEB_SOURCES) \
		--no-entry -sWASM=1 -sMODULARIZE=1 -sEXPORT_NAME=createEnenModule \
		-sENVIRONMENT=web -sFILESYSTEM=1 -sALLOW_MEMORY_GROWTH=1 \
		-sEXPORTED_FUNCTIONS=$(WEB_EXPORTS) \
		-sEXPORTED_RUNTIME_METHODS='["FS","ccall"]' -o $(WEB_MODULE)
	chmod 0644 $(WEB_MODULE) $(WEB_WASM)

$(WEB_WASM): $(WEB_MODULE)
	@if [ ! -f "$@" ]; then $(MAKE) --always-make $(WEB_MODULE); fi

$(INR_WEB_MODULE): $(INR_WEB_SOURCES) src/inr_image.h src/nn.h src/model.h src/training.h \
		src/io/model_io.h src/io/atomic_file.h src/model_internal.h Makefile
	$(EMCC) $(CPPFLAGS) -O3 -std=c11 $(INR_WEB_SOURCES) \
		--no-entry -sWASM=1 -sMODULARIZE=1 -sEXPORT_NAME=createInrModule \
		-sENVIRONMENT=web -sFILESYSTEM=1 -sALLOW_MEMORY_GROWTH=1 \
		-sEXPORTED_FUNCTIONS=$(INR_WEB_EXPORTS) \
		-sEXPORTED_RUNTIME_METHODS='["FS","ccall"]' -o $(INR_WEB_MODULE)
	chmod 0644 $(INR_WEB_MODULE) $(INR_WEB_WASM)

$(INR_WEB_WASM): $(INR_WEB_MODULE)
	@if [ ! -f "$@" ]; then $(MAKE) --always-make $(INR_WEB_MODULE); fi

$(WEB_SOURCE_ASSET): src/nn.c
	cp $< $@
	chmod 0644 $@

$(BUILD_DIR)/%.o: src/%.c
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/test_%.o: tests/test_%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

check: all $(addprefix $(BUILD_DIR)/,test_gradients test_core test_enl test_web_api)
	./$(BUILD_DIR)/test_gradients
	./$(BUILD_DIR)/test_core
	./$(BUILD_DIR)/test_enl
	./$(BUILD_DIR)/enen_gate test
	./$(BUILD_DIR)/test_web_api
	./$(BUILD_DIR)/convert_optdigits datasets/optdigits.tra $(BUILD_DIR)/train.csv datasets/optdigits.tes $(BUILD_DIR)/test.csv
	cmp datasets/UCI_digits_train.csv $(BUILD_DIR)/train.csv
	cmp datasets/UCI_digits_test.csv $(BUILD_DIR)/test.csv
	sh tests/test_cli.sh

clean:
	rm -rf $(BUILD_DIR) $(WEB_MODULE) $(WEB_WASM) $(WEB_SOURCE_ASSET) \
		$(INR_WEB_MODULE) $(INR_WEB_WASM)

-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/*/*.d)
