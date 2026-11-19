/**
 * @file boruvka_serial.cpp
 * @brief Serial implementation of Boruvka's Minimum Spanning Tree (MST) algorithm
 *        using Compressed Sparse Row (CSR) graph representation and Disjoint Set Union (DSU).
 *
 * Serves as the CPU baseline for benchmarking against the CUDA parallel implementation.
 */

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

constexpr long long MOD = 1000000007LL;

struct RawEdge {
    int src;
    int dest;
    int weight;
};

struct CSRGraph {
    int V;
    int E; // directed edge count (2 * undirected E)
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<int> weights;
};

static int parse_edge_type(const std::string& s) {
    if (s == "normal") return 1;
    if (s == "green") return 2;
    if (s == "dept") return 3;
    if (s == "traffic") return 5;
    return 0;
}

static CSRGraph build_csr(int V, const std::vector<RawEdge>& edges) {
    CSRGraph g;
    g.V = V;
    g.E = static_cast<int>(edges.size());
    g.row_ptr.assign(V + 1, 0);
    g.col_idx.resize(g.E);
    g.weights.resize(g.E);

    for (const auto& e : edges) {
        g.row_ptr[e.src + 1]++;
    }
    for (int i = 1; i <= V; ++i) {
        g.row_ptr[i] += g.row_ptr[i - 1];
    }

    std::vector<int> offset = g.row_ptr;
    for (const auto& e : edges) {
        int pos = offset[e.src]++;
        g.col_idx[pos] = e.dest;
        g.weights[pos] = e.weight;
    }

    return g;
}

class DisjointSet {
public:
    explicit DisjointSet(int n) : parent_(n), rank_(n, 0) {
        for (int i = 0; i < n; ++i) {
            parent_[i] = i;
        }
    }

    int find(int x) {
        int root = x;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[x] != root) {
            int next = parent_[x];
            parent_[x] = root;
            x = next;
        }
        return root;
    }

    bool unite(int a, int b) {
        int ra = find(a);
        int rb = find(b);
        if (ra == rb) return false;
        if (rank_[ra] < rank_[rb]) std::swap(ra, rb);
        parent_[rb] = ra;
        if (rank_[ra] == rank_[rb]) rank_[ra]++;
        return true;
    }

private:
    std::vector<int> parent_;
    std::vector<int> rank_;
};

static long long boruvka_mst(const CSRGraph& g, int& iterations_out) {
    int V = g.V;
    if (V <= 1) {
        iterations_out = 0;
        return 0;
    }

    DisjointSet dsu(V);
    int num_components = V;
    long long total_weight = 0;
    iterations_out = 0;

    // Pack (weight, edge_idx) into uint64_t for deterministic tie-breaking,
    // matching the GPU implementation's 64-bit packed comparison.
    std::vector<uint64_t> cheapest(V);
    constexpr uint64_t INF = UINT64_MAX;

    while (num_components > 1) {
        std::fill(cheapest.begin(), cheapest.end(), INF);
        bool any_merged = false;

        // Find cheapest outgoing edge for each component
        for (int u = 0; u < V; ++u) {
            int ru = dsu.find(u);
            for (int ei = g.row_ptr[u]; ei < g.row_ptr[u + 1]; ++ei) {
                int v = g.col_idx[ei];
                int rv = dsu.find(v);
                if (ru == rv) continue;

                uint64_t packed = (static_cast<uint64_t>(g.weights[ei]) << 32) |
                                  static_cast<uint32_t>(ei);
                if (packed < cheapest[ru]) {
                    cheapest[ru] = packed;
                }
            }
        }

        // Merge components along chosen cheapest edges
        for (int comp = 0; comp < V; ++comp) {
            if (cheapest[comp] == INF) continue;

            uint64_t val = cheapest[comp];
            int ei = static_cast<int>(val & 0xFFFFFFFFULL);
            int wt = static_cast<int>(val >> 32);
            int dest = g.col_idx[ei];

            if (dsu.unite(comp, dest)) {
                total_weight = (total_weight + wt) % MOD;
                num_components--;
                any_merged = true;
            }
        }

        iterations_out++;
        if (!any_merged) break; // Disconnected graph
    }

    return total_weight;
}

int main(int argc, char** argv) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            bench_mode = true;
        }
    }

    int V, E;
    if (!(std::cin >> V >> E)) {
        std::cerr << "Error: failed to read V and E\n";
        return 1;
    }

    std::vector<RawEdge> edges;
    edges.reserve(static_cast<size_t>(E) * 2);

    for (int i = 0; i < E; ++i) {
        int u, v, wt;
        std::string s;
        std::cin >> u >> v >> wt >> s;
        int type_mult = std::max(1, std::min(5, parse_edge_type(s)));
        int adj_wt = std::max(1, wt) * type_mult;

        edges.push_back({u, v, adj_wt});
        edges.push_back({v, u, adj_wt});
    }

    auto t_start = std::chrono::high_resolution_clock::now();

    CSRGraph graph = build_csr(V, edges);
    int iterations = 0;
    long long mst_weight = boruvka_mst(graph, iterations);

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    std::cout << (mst_weight % MOD) << "\n";

    if (bench_mode) {
        std::cerr << "ALGO=serial_boruvka V=" << V << " E=" << E
                  << " ITERS=" << iterations
                  << " WEIGHT=" << (mst_weight % MOD)
                  << " TIME_MS=" << elapsed_ms << "\n";
    }

    return 0;
}
