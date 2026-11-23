CXX      := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra

NVCC     := nvcc
NVCCFLAGS := -O3 -std=c++17

BIN_DIR  := bin
SERIAL_BIN := $(BIN_DIR)/boruvka_serial
CUDA_BIN   := $(BIN_DIR)/boruvka_cuda

.PHONY: all serial cuda test bench clean

all: serial

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

serial: $(SERIAL_BIN)

$(SERIAL_BIN): src/serial/boruvka_serial.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

cuda: $(CUDA_BIN)

$(CUDA_BIN): src/cuda/boruvka_cuda.cu | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

test: serial
	@bash scripts/run_tests.sh $(SERIAL_BIN)

test-cuda: cuda
	@bash scripts/run_tests.sh $(CUDA_BIN)

bench: serial
	@python3 scripts/benchmark.py --runs 3

clean:
	rm -rf $(BIN_DIR) build
