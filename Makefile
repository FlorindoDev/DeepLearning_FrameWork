CC = gcc
CFLAGS = -std=c17 -Wall -Wextra -O2

ifeq ($(OS),Windows_NT)
	AF_DEFAULT_DIR = C:/Program Files/ArrayFire/v3
else
	AF_DEFAULT_DIR = $(if $(wildcard /opt/arrayfire/include/arrayfire.h),/opt/arrayfire,$(if $(wildcard /opt/ArrayFire-3.10.0-Linux/include/arrayfire.h),/opt/ArrayFire-3.10.0-Linux,/opt/arrayfire))
	LDLIBS_EXTRA = -lm
	AF_RUNTIME_LIB_DIR = $(if $(filter /%,$(firstword $(AF_LIB_DIR))),$(AF_LIB_DIR),$(CURDIR)/$(AF_LIB_DIR))
	LDFLAGS_EXTRA = -Wl,--disable-new-dtags,-rpath,"$(AF_RUNTIME_LIB_DIR)"
endif

# AF_DIR: argomento di make o variabile ambiente; altrimenti AF_PATH o percorso standard.
AF_DIR ?= $(if $(strip $(AF_PATH)),$(subst \,/,$(AF_PATH)),$(AF_DEFAULT_DIR))
AF_LIB_DIR ?= $(if $(wildcard $(AF_DIR)/lib64/libafcpu.so*),$(AF_DIR)/lib64,$(AF_DIR)/lib)


CPPFLAGS = -I"$(AF_DIR)/include"     			#serve per trovare i file include
LDFLAGS = -L"$(AF_LIB_DIR)" $(LDFLAGS_EXTRA)	#percorsi delle librerie per linking e runtime
LDLIBS = -lafcpu $(LDLIBS_EXTRA)				#serve per far trovare la singola libreria(in c ci sono i .lib)

ifeq ($(OS),Windows_NT)
TARGET = frame_work.exe
TEST_TARGET = framework_tests.exe
TEST_COMMAND = .\$(TEST_TARGET)
else
TARGET = frame_work
TEST_TARGET = framework_tests
TEST_COMMAND = ./$(TEST_TARGET)
endif

LIB_SOURCES = container/graph.c container/vector.c container/graph_cleanup.c autograd/backpropagation.c normalization/norm.c \
              activation_functions/activation_function.c loss/loss.c \
              models/MLP/MLP.c models/Transformer/Transformer.c optimizers/optimizer.c

LIB_HEADERS = $(wildcard container/*.h autograd/*.h normalization/*.h activation_functions/*.h loss/*.h models/MLP/*.h models/Transformer/*.h optimizers/*.h) general.h
DATA_SOURCES = data/mnist_loader.c data/contains_b.c data/majority_ab.c
DATA_HEADERS = $(wildcard data/*.h)

TEST_SOURCES = tests/test_runner.c tests/test_common.c tests/graph_fixture.c \
               tests/test_operations.c tests/test_graph_classic.c \
               tests/test_graph_shared.c tests/test_batches.c tests/test_transformer.c \
               tests/test_rms_graph.c tests/test_transformer_backward.c

TEST_HEADERS = $(wildcard tests/*.h)

.PHONY: all build test rebuild cleanAll clean setup-windows setup-linux

all: build

build: $(TARGET)

$(TARGET): main.c $(DATA_SOURCES) $(DATA_HEADERS) $(LIB_SOURCES) $(LIB_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) main.c $(DATA_SOURCES) $(LIB_SOURCES) $(LDFLAGS) -o $@ $(LDLIBS)

$(TEST_TARGET): $(TEST_SOURCES) $(TEST_HEADERS) data/contains_b.c data/contains_b.h data/majority_ab.c data/majority_ab.h $(LIB_SOURCES) $(LIB_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(TEST_SOURCES) data/contains_b.c data/majority_ab.c $(LIB_SOURCES) $(LDFLAGS) -o $@ $(LDLIBS)

test: $(TEST_TARGET)
	$(TEST_COMMAND)

setup-windows:
	cmd /c "scripts\download_arrayfire.bat"

setup-linux:
	bash scripts/download_arrayfire.sh

rebuild:
	$(MAKE) cleanAll
	$(MAKE) build

clean:
ifeq ($(OS),Windows_NT)
	powershell.exe -NoProfile -Command "Get-ChildItem -Path './*' -Include '*.o' -File | Remove-Item -Force -ErrorAction Stop"
else
	$(RM) *.o
endif

cleanAll: clean
ifeq ($(OS),Windows_NT)
	powershell.exe -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue '$(TARGET)', '$(TEST_TARGET)'"
else
	$(RM) $(TARGET) $(TEST_TARGET)
endif
