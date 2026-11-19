# CUDA Parallel Borůvka's MST

A benchmarked implementation of **Borůvka's Minimum Spanning Tree (MST)** algorithm comparing a **Serial CPU (C++17)** baseline against a **Parallel GPU (CUDA)** implementation using Compressed Sparse Row (CSR) graph representation.

## Project Structure

```
cuda-boruvka-mst/
├── src/
│   ├── serial/
│   │   └── boruvka_serial.cpp   # CPU baseline (CSR + DSU + Borůvka)
│   └── cuda/                    # GPU implementation (coming next)
├── scripts/
│   └── run_tests.sh             # Correctness & timing test runner
├── Makefile
└── README.md
```

## Build & Run

### Serial CPU Baseline
```bash
make serial
./bin/boruvka_serial < input.txt
# With timing & iteration metrics:
./bin/boruvka_serial --bench < input.txt
```
