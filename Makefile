CXX      := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra

NVCC     := nvcc
NVCCFLAGS := -O3 -std=c++17

BIN_DIR    := bin
SERIAL_BIN := $(BIN_DIR)/boruvka_serial
CUDA_BIN   := $(BIN_DIR)/boruvka_cuda
GEN_BIN    := $(BIN_DIR)/gen_graph

.PHONY: all serial cuda gen test test-cuda bench bench-large clean

all: serial gen

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

serial: $(SERIAL_BIN)

$(SERIAL_BIN): src/serial/boruvka_serial.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

cuda: $(CUDA_BIN)

$(CUDA_BIN): src/cuda/boruvka_cuda.cu | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

gen: $(GEN_BIN)

$(GEN_BIN): src/tools/gen_graph.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

test: serial
	@bash scripts/run_tests.sh $(SERIAL_BIN)

test-cuda: cuda
	@bash scripts/run_tests.sh $(CUDA_BIN)

bench: serial gen
	@python3 scripts/benchmark.py --preset standard --runs 3

bench-large: serial gen
	@python3 scripts/benchmark.py --preset large --runs 3 --out-csv results/benchmark_large.csv

clean:
	rm -rf $(BIN_DIR) build
