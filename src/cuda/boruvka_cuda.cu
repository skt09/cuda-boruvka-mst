#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>

#define MOD 1000000007ULL
#define BLOCK_SIZE 256

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct Edge {
    int src, dest, weight, type;
};

// Parallel CSR construction

__global__ void countEdgesPerVertex(const Edge* edges, int* counts, int E) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < E) {
        atomicAdd(&counts[edges[idx].src], 1);
    }
}

__global__ void scan_block(const int* in, int* out, int* block_sums, int N) {
    extern __shared__ int temp[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    temp[tid] = (idx < N) ? in[idx] : 0;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        int t = (tid >= offset) ? temp[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) temp[tid] += t;
        __syncthreads();
    }

    if (idx < N) out[idx] = (tid > 0) ? temp[tid - 1] : 0;
    if (tid == blockDim.x - 1 && block_sums) {
        block_sums[blockIdx.x] = temp[tid];
    }
}

__global__ void scan_sums_single(int* block_sums, int num_blocks) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int sum = 0;
        for (int i = 0; i < num_blocks; i++) {
            int tmp = block_sums[i];
            block_sums[i] = sum;
            sum += tmp;
        }
    }
}

__global__ void scan_add(int* out, const int* block_sums, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && blockIdx.x > 0) {
        out[idx] += block_sums[blockIdx.x];
    }
}

__global__ void buildCSR(const Edge* edges, const int* row_ptr, int* col_idx,
                         int* weights, int* edge_ids, int* temp_counts, int E) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < E) {
        int src = edges[idx].src;
        int pos = atomicAdd(&temp_counts[src], 1) + row_ptr[src];

        int mult = max(1, min(5, edges[idx].type));
        col_idx[pos] = edges[idx].dest;
        weights[pos] = max(1, edges[idx].weight) * mult;
        // Both (u,v) and (v,u) share the same undirected edge ID so tie-breaking is symmetric
        edge_ids[pos] = idx >> 1;
    }
}

// Parallel Boruvka

__global__ void initUF(int* parent, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < V) parent[idx] = idx;
}

__global__ void resetCheapest(unsigned long long* cheapest, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < V) cheapest[idx] = 0xFFFFFFFFFFFFFFFFULL;
}

__global__ void findCheapest(const int* row_ptr, const int* col_idx,
                             const int* weights, const int* edge_ids,
                             const int* parent, unsigned long long* cheapest,
                             int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V) return;

    int myRoot = parent[idx];
    int start = row_ptr[idx];
    int end = row_ptr[idx + 1];

    for (int i = start; i < end; i++) {
        int destRoot = parent[col_idx[i]];
        if (destRoot == myRoot) continue;

        unsigned long long val =
            ((unsigned long long)weights[i] << 32) | (unsigned int)edge_ids[i];
        atomicMin(&cheapest[myRoot], val);
    }
}

__global__ void addCheapest(const Edge* edges, const int* parent_snap,
                            int* parent, const unsigned long long* cheapest,
                            int* mstWt, int* mstSize, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V || parent_snap[idx] != idx) return;

    unsigned long long min_val = cheapest[idx];
    if (min_val == 0xFFFFFFFFFFFFFFFFULL) return;

    int eid = (int)(min_val & 0xFFFFFFFFULL);
    int weight = (int)(min_val >> 32);

    int ru = parent_snap[edges[2 * eid].src];
    int rv = parent_snap[edges[2 * eid].dest];
    int destRoot = (ru == idx) ? rv : ru;
    if (destRoot == idx) return;

    if (cheapest[destRoot] == min_val && idx > destRoot) return;

    parent[idx] = destRoot;
    int pos = atomicAdd(mstSize, 1);
    mstWt[pos] = weight;
}

__global__ void updateComps(int* parent, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < V) {
        int curr = idx;
        while (curr != parent[curr]) {
            curr = parent[curr];
        }
        parent[idx] = curr;
    }
}

// Parallel MST weight reduction

__global__ void sumMSTWeight(const int* mstWt, int mstSize,
                             unsigned long long* finalWeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long my_val = 0;

    for (int i = idx; i < mstSize; i += blockDim.x * gridDim.x) {
        my_val = (my_val + (unsigned long long)mstWt[i]) % MOD;
    }

    __shared__ unsigned long long sdata[BLOCK_SIZE];
    sdata[threadIdx.x] = my_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = (sdata[threadIdx.x] + sdata[threadIdx.x + s]) % MOD;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(finalWeight, sdata[0]);
    }
}

static int parseEdgeType(const std::string& s) {
    if (s == "normal") return 1;
    if (s == "green") return 2;
    if (s == "dept") return 3;
    if (s == "traffic") return 5;
    return 0;
}

int main(int argc, char** argv) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    bool bench = false;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--bench") bench = true;
    }

    int V, E;
    if (!(std::cin >> V >> E)) {
        std::cerr << "Failed to read V and E\n";
        return 1;
    }

    std::vector<Edge> edges;
    edges.reserve((size_t)E * 2);
    for (int i = 0; i < E; i++) {
        int u, v, wt;
        std::string s;
        std::cin >> u >> v >> wt >> s;
        int type = parseEdgeType(s);
        edges.push_back({u, v, wt, type});
        edges.push_back({v, u, wt, type});
    }

    int doubleE = (int)edges.size();
    auto t0 = std::chrono::high_resolution_clock::now();

    cudaEvent_t ev_start, ev_h2d, ev_csr, ev_boruvka, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d));
    CUDA_CHECK(cudaEventCreate(&ev_csr));
    CUDA_CHECK(cudaEventCreate(&ev_boruvka));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    Edge* d_edges = nullptr;
    int *d_row_ptr = nullptr, *d_col_idx = nullptr, *d_weights = nullptr;
    int *d_edge_ids = nullptr, *d_temp_counts = nullptr;
    int *d_parent = nullptr, *d_parent_snap = nullptr;
    unsigned long long* d_cheapest = nullptr;
    int *d_mstWt = nullptr, *d_mstSize = nullptr;
    unsigned long long* d_finalWeight = nullptr;

    CUDA_CHECK(cudaMalloc(&d_edges, std::max(1, doubleE) * sizeof(Edge)));
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (V + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, std::max(1, doubleE) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_weights, std::max(1, doubleE) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_edge_ids, std::max(1, doubleE) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_temp_counts, std::max(1, V) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_parent, std::max(1, V) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_parent_snap, std::max(1, V) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cheapest, std::max(1, V) * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_mstWt, std::max(1, V) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_mstSize, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_finalWeight, sizeof(unsigned long long)));

    CUDA_CHECK(cudaEventRecord(ev_start));

    if (doubleE > 0) {
        CUDA_CHECK(cudaMemcpy(d_edges, edges.data(), doubleE * sizeof(Edge),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_row_ptr, 0, (V + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_temp_counts, 0, std::max(1, V) * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_mstSize, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_finalWeight, 0, sizeof(unsigned long long)));

    CUDA_CHECK(cudaEventRecord(ev_h2d));

    int e_blocks = (doubleE + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int v_blocks = (V + BLOCK_SIZE - 1) / BLOCK_SIZE;

    if (doubleE > 0) {
        countEdgesPerVertex<<<e_blocks, BLOCK_SIZE>>>(d_edges, d_row_ptr, doubleE);
        CUDA_CHECK(cudaGetLastError());

        int num_blocks = (V + 1 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int* d_block_sums = nullptr;
        CUDA_CHECK(cudaMalloc(&d_block_sums, num_blocks * sizeof(int)));

        scan_block<<<num_blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(int)>>>(
            d_row_ptr, d_row_ptr, d_block_sums, V + 1);
        CUDA_CHECK(cudaGetLastError());

        if (num_blocks > 1) {
            scan_sums_single<<<1, 1>>>(d_block_sums, num_blocks);
            CUDA_CHECK(cudaGetLastError());
            scan_add<<<num_blocks, BLOCK_SIZE>>>(d_row_ptr, d_block_sums, V + 1);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaFree(d_block_sums));

        buildCSR<<<e_blocks, BLOCK_SIZE>>>(d_edges, d_row_ptr, d_col_idx,
                                           d_weights, d_edge_ids, d_temp_counts, doubleE);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(ev_csr));

    if (V > 0) {
        initUF<<<v_blocks, BLOCK_SIZE>>>(d_parent, V);
        CUDA_CHECK(cudaGetLastError());
    }

    int mstSize = 0, prevMstSize = -1, iters = 0;
    while (mstSize < V - 1 && mstSize != prevMstSize) {
        prevMstSize = mstSize;

        resetCheapest<<<v_blocks, BLOCK_SIZE>>>(d_cheapest, V);
        CUDA_CHECK(cudaGetLastError());

        findCheapest<<<v_blocks, BLOCK_SIZE>>>(d_row_ptr, d_col_idx, d_weights,
                                               d_edge_ids, d_parent, d_cheapest, V);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(d_parent_snap, d_parent,
                              std::max(1, V) * sizeof(int),
                              cudaMemcpyDeviceToDevice));

        addCheapest<<<v_blocks, BLOCK_SIZE>>>(d_edges, d_parent_snap, d_parent,
                                              d_cheapest, d_mstWt, d_mstSize, V);
        CUDA_CHECK(cudaGetLastError());

        updateComps<<<v_blocks, BLOCK_SIZE>>>(d_parent, V);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(&mstSize, d_mstSize, sizeof(int), cudaMemcpyDeviceToHost));
        iters++;
    }

    CUDA_CHECK(cudaEventRecord(ev_boruvka));

    if (mstSize > 0) {
        int reduce_blocks = (mstSize + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sumMSTWeight<<<reduce_blocks, BLOCK_SIZE>>>(d_mstWt, mstSize, d_finalWeight);
        CUDA_CHECK(cudaGetLastError());
    }

    unsigned long long finalWeight = 0;
    CUDA_CHECK(cudaMemcpy(&finalWeight, d_finalWeight,
                          sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(ev_end));
    CUDA_CHECK(cudaEventSynchronize(ev_end));

    auto t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    float h2d_ms = 0, csr_ms = 0, boruvka_ms = 0, gpu_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_start, ev_h2d));
    CUDA_CHECK(cudaEventElapsedTime(&csr_ms, ev_h2d, ev_csr));
    CUDA_CHECK(cudaEventElapsedTime(&boruvka_ms, ev_csr, ev_boruvka));
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev_start, ev_end));

    std::cout << (finalWeight % MOD) << "\n";

    if (bench) {
        std::cerr << "ALGO=cuda_boruvka V=" << V << " E=" << E
                  << " ITERS=" << iters
                  << " WEIGHT=" << (finalWeight % MOD)
                  << " TIME_MS=" << total_ms
                  << " GPU_MS=" << gpu_ms
                  << " H2D_MS=" << h2d_ms
                  << " CSR_MS=" << csr_ms
                  << " BORUVKA_MS=" << boruvka_ms << "\n";
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_h2d));
    CUDA_CHECK(cudaEventDestroy(ev_csr));
    CUDA_CHECK(cudaEventDestroy(ev_boruvka));
    CUDA_CHECK(cudaEventDestroy(ev_end));

    CUDA_CHECK(cudaFree(d_edges));
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_edge_ids));
    CUDA_CHECK(cudaFree(d_temp_counts));
    CUDA_CHECK(cudaFree(d_parent));
    CUDA_CHECK(cudaFree(d_parent_snap));
    CUDA_CHECK(cudaFree(d_cheapest));
    CUDA_CHECK(cudaFree(d_mstWt));
    CUDA_CHECK(cudaFree(d_mstSize));
    CUDA_CHECK(cudaFree(d_finalWeight));

    return 0;
}
