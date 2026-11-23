# CUDA Parallel Borůvka's MST

A benchmarked implementation of **Borůvka's Minimum Spanning Tree (MST)** algorithm comparing a **Serial CPU (C++17)** baseline against a **Parallel GPU (CUDA)** implementation using Compressed Sparse Row (CSR) graph representation.

## Architecture Overview

1. **Parallel CSR Construction (`boruvka_cuda.cu`)**:
   - Edge counting via `atomicAdd` per source vertex.
   - Block-wise Hillis-Steele exclusive prefix scan (`scan_block`, `scan_sums_single`, `scan_add`) to compute `row_ptr`.
   - Parallel scatter into `col_idx` and `weights` with edge-type multipliers (`normal=1`, `green=2`, `dept=3`, `traffic=5`).
2. **Race-Free Parallel Borůvka**:
   - Encodes `(weight, edge_idx)` into a single 64-bit integer and uses `atomicMin` on `cheapest[root]` for deterministic, race-free minimum edge selection.
   - Symmetry-breaking on mutual minimum edges (`idx < destRoot`) prevents length-2 cycles.
   - Pointer-jumping path compression (`updateComps`) flattens component trees each iteration.
3. **Parallel MST Weight Reduction**:
   - Shared-memory block reduction + `atomicAdd` modulo `1000000007`.

## Project Structure

```
cuda-boruvka-mst/
├── src/
│   ├── serial/
│   │   └── boruvka_serial.cpp   # CPU baseline (CSR + DSU + Borůvka)
│   └── cuda/
│       └── boruvka_cuda.cu      # CUDA implementation with cudaEvent profiling
├── scripts/
│   ├── generate_graph.py        # Synthetic connected weighted graph generator
│   ├── benchmark.py             # Serial vs CUDA benchmark & verification runner
│   └── run_tests.sh             # Test suite runner
├── Makefile
└── README.md
```

## Build & Run

### Serial CPU Baseline
```bash
make serial
make test
./bin/boruvka_serial --bench < input.txt
```

### CUDA GPU Implementation (requires NVIDIA GPU + `nvcc`)
```bash
make cuda
make test-cuda
./bin/boruvka_cuda --bench < input.txt
```

### Run Benchmarks
```bash
# Generates synthetic graphs (10K–200K vertices, up to 2M edges) and benchmarks available binaries:
make bench
```
