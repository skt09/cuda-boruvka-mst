/**
 * @file gen_graph.cpp
 * @brief Fast synthetic connected weighted graph generator for large-scale
 *        (millions of vertices/edges) MST benchmarking.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static const char* EDGE_TYPES[] = {"normal", "green", "dept", "traffic"};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <V> <E> [seed] [max_weight]\n", argv[0]);
        return 1;
    }

    int V = std::atoi(argv[1]);
    long long E = std::atoll(argv[2]);
    uint64_t seed = (argc >= 4) ? std::strtoull(argv[3], nullptr, 10) : 42ULL;
    int max_weight = (argc >= 5) ? std::atoi(argv[4]) : 1000;

    if (V < 2) V = 2;
    if (E < V - 1) E = V - 1;

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> wt_dist(1, max_weight);
    std::uniform_int_distribution<int> type_dist(0, 3);
    std::uniform_int_distribution<int> node_dist(0, V - 1);

    // Buffered stdout for high-throughput generation
    static char out_buf[1 << 20];
    std::setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf));

    std::printf("%d %lld\n", V, E);

    // Random spanning tree backbone for guaranteed connectivity
    std::vector<int> nodes(V);
    std::iota(nodes.begin(), nodes.end(), 0);
    std::shuffle(nodes.begin(), nodes.end(), rng);

    for (int i = 1; i < V; ++i) {
        std::uniform_int_distribution<int> prev_dist(0, i - 1);
        int u = nodes[i];
        int v = nodes[prev_dist(rng)];
        int wt = wt_dist(rng);
        const char* et = EDGE_TYPES[type_dist(rng)];
        std::printf("%d %d %d %s\n", u, v, wt, et);
    }

    long long remaining = E - (V - 1);
    for (long long i = 0; i < remaining; ++i) {
        int u = node_dist(rng);
        int v = node_dist(rng);
        while (v == u) {
            v = node_dist(rng);
        }
        int wt = wt_dist(rng);
        const char* et = EDGE_TYPES[type_dist(rng)];
        std::printf("%d %d %d %s\n", u, v, wt, et);
    }

    return 0;
}
