# CUDA Parallel Borůvka's MST

A benchmarked implementation of **Borůvka's Minimum Spanning Tree (MST)** algorithm comparing a **Serial CPU (C++17)** baseline against a **Parallel GPU (CUDA)** implementation using Compressed Sparse Row (CSR) graph representation.

## Origin & Bug Fix History

An initial CUDA version of this solver was written during the **CS6023 (GPU Programming)** course (**Jan–May 2025**). That original implementation had two subtle concurrency bugs that surfaced when scaling to larger graphs:

1. **Directed CSR Index Cycle**: `findCheapest` packed `(weight, csr_idx)` using the *directed* CSR edge index. Since `(u, v)` and `(v, u)` occupy different indices in `col_idx`, mutual minimum-edge picks between two components produced unequal keys (`dest_min_val != min_val`), creating cycles in `parent[]` and causing `updateComps` to hang on the GPU.
2. **Read-Write Race in `addCheapest`**: Component roots updated `parent[idx]` concurrently while other threads read `parent[]` to resolve destination roots.

The current implementation resolves both issues by assigning each undirected edge a **canonical edge ID** (`idx >> 1`) during CSR construction and using a read-only `parent` snapshot (`d_parent_snap`) during component merging.

## Architecture Overview

1. **Parallel CSR Construction (`boruvka_cuda.cu`)**:
   - Edge counting via `atomicAdd` per source vertex.
   - Block-wise Hillis-Steele exclusive prefix scan (`scan_block`, `scan_sums_single`, `scan_add`) to compute `row_ptr`.
   - Parallel scatter into `col_idx`, `weights`, and canonical undirected `edge_ids` (`idx >> 1`) with edge-type multipliers (`normal=1`, `green=2`, `dept=3`, `traffic=5`).
2. **Race-Free, Cycle-Free Parallel Borůvka**:
   - Encodes `(weight, undirected_edge_id)` into a 64-bit integer and uses `atomicMin` on `cheapest[root]` for deterministic edge selection.
   - Unique undirected edge IDs establish a strict total order (preventing cycles of length $\ge 3$), while exact symmetry-breaking (`cheapest[destRoot] == min_val && idx > destRoot`) prevents length-2 cycles.
   - Snapshot-based merging (`d_parent_snap`) followed by pointer-jumping path compression (`updateComps`).
3. **Parallel MST Weight Reduction**:
   - Shared-memory block reduction + `atomicAdd` modulo `1000000007`.

## Project Structure

```
cuda-boruvka-mst/
├── src/
│   ├── serial/
│   │   └── boruvka_serial.cpp   # CPU baseline (CSR + DSU + Borůvka)
│   ├── cuda/
│   │   └── boruvka_cuda.cu      # CUDA implementation with cudaEvent profiling
│   └── tools/
│       └── gen_graph.cpp        # Fast C++17 synthetic connected graph generator
├── scripts/
│   ├── generate_graph.py        # Python graph generator fallback
│   ├── benchmark.py             # Serial vs CUDA benchmark & verification runner
│   └── run_tests.sh             # Test suite runner
├── results/
│   ├── benchmark.csv            # Standard suite results
│   └── benchmark_large.csv      # Large-scale suite results (up to 40M edges)
├── Makefile
└── README.md
```

## Build & Run

```bash
# Build serial baseline and graph generator
make all

# Build CUDA implementation (requires NVIDIA GPU + nvcc)
make cuda

# Run correctness tests
make test
make test-cuda

# Run benchmarks (3 runs averaged per dataset)
make bench
make bench-large
```

## Graph Model & Benchmark Datasets

### Input & Weight Model
- **Undirected Weighted Graph**: Input specifies `V` vertices (`0` to `V - 1`) and `E` undirected edges `(u, v, w, type)`.
- **Edge-Type Multipliers**: Each edge carries a semantic category that scales its base weight:
  - `normal`: `1x`
  - `green`: `2x`
  - `dept`: `3x`
  - `traffic`: `5x`
  - Effective weight is `max(1, w) * multiplier`, and the final MST weight is reported modulo `1000000007`.

### Synthetic Graph Distribution (`gen_graph.cpp`)
- **Connectivity Guarantee**: Each synthetic graph starts with a random spanning tree over a shuffled permutation of all `V` vertices.
- **Edge Sampling**: The remaining `E - (V - 1)` edges are sampled uniformly at random between distinct vertex pairs `(u, v)`.
- **Weight & Type Distribution**: Base weights `w` are drawn uniformly from `[1, 1000]`, and edge types are chosen uniformly at random from `{normal, green, dept, traffic}`, producing effective weights in `[1, 5000]`.
- **Scale & Density Mix**: Covers sparse graphs (`E/V` from `4` to `10`, scaling up to `5M` vertices / `40M` edges) and high-density graphs (`dense_2k`, `dense_5k`, and `dense_10k_20m` with `E/V = 2000`).

## Benchmark Machine Specs

- **GPU**: NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, Driver `595.58.03`)
- **CPU**: Intel Core Ultra 9 285K (24 cores / 24 threads)
- **Memory**: 62 GiB RAM
- **OS**: Ubuntu 24.04.5 LTS
- **CUDA / Compiler**: CUDA 13.2 (`V13.2.78`), `g++ 13.3.0` (`-O3 -std=c++17`)

## Benchmark Results

All outputs verified exact (`PASS`) between `boruvka_serial` and `boruvka_cuda` on the RTX 5090 testbed.
`CUDA Total` includes `cudaMalloc`, H2D/D2H transfers, and CUDA context initialization (~120–140 ms fixed overhead); `CUDA Kernel` measures GPU execution (`H2D + CSR + Borůvka + Reduction`) via `cudaEventElapsedTime`.

### Standard Suite (`10K` – `200K` vertices)

| Dataset | V | E | Serial (ms) | CUDA Total (ms) | CUDA Kernel (ms) | Speedup (Total) | Verified |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `sparse_10k` | 10,000 | 40,000 | 3.072 | 155.810 | 1.985 | 0.02x | PASS |
| `sparse_50k` | 50,000 | 200,000 | 20.817 | 134.312 | 9.981 | 0.15x | PASS |
| `sparse_100k` | 100,000 | 400,000 | 35.121 | 144.193 | 19.582 | 0.24x | PASS |
| `medium_200k` | 200,000 | 1,000,000 | 82.959 | 162.221 | 37.279 | 0.51x | PASS |
| `dense_2k` | 2,000 | 500,000 | 12.712 | 148.772 | 23.871 | 0.09x | PASS |
| `dense_5k` | 5,000 | 2,000,000 | 60.054 | 219.553 | 98.919 | 0.27x | PASS |

### Large-Scale Suite (`500K` – `5M` vertices, up to `40M` edges)

| Dataset | V | E | Serial (ms) | CUDA Total (ms) | CUDA Kernel (ms) | Speedup (Total) | Verified |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `large_500k` | 500,000 | 5,000,000 | 412.589 | 167.308 | 18.738 | **2.47x** | PASS |
| `large_1m` | 1,000,000 | 10,000,000 | 911.122 | 192.648 | 39.942 | **4.73x** | PASS |
| `xlarge_2m` | 2,000,000 | 20,000,000 | 2,002.603 | 237.387 | 82.851 | **8.44x** | PASS |
| `xxlarge_5m` | 5,000,000 | 40,000,000 | 5,312.570 | 371.602 | 172.432 | **14.30x** | PASS |
| `dense_10k_20m` | 10,000 | 20,000,000 | 707.699 | 219.403 | 67.165 | **3.23x** | PASS |

### Key Takeaways
- **Crossover Point**: Below ~200K vertices, CUDA context/allocation overhead (~130 ms) outweighs compute time. Above 500K vertices, GPU parallelism dominates.
- **Peak Speedup**: On `xxlarge_5m` (5M vertices, 40M undirected edges), end-to-end GPU execution achieves **14.30x** speedup over single-threaded C++ (`371.6 ms` vs `5,312.6 ms`), with GPU kernel + H2D time at `172.4 ms` (**30.8x**).

## Acknowledgments

*Note: The benchmarking scripts (`scripts/generate_graph.py`, `scripts/benchmark.py`, `src/tools/gen_graph.cpp`) and this `README.md` were AI-generated and human-verified by **Sanket Tarafder**.*
