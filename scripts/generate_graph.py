#!/usr/bin/env python3
"""Synthetic weighted graph generator for Boruvka MST benchmarking."""

import argparse
import random
import sys

EDGE_TYPES = ("normal", "green", "dept", "traffic")


def generate_graph(num_vertices: int, num_edges: int, seed: int, max_weight: int) -> None:
    rng = random.Random(seed)
    if num_edges < num_vertices - 1:
        num_edges = num_vertices - 1

    out = sys.stdout
    out.write(f"{num_vertices} {num_edges}\n")

    seen = set()

    # Spanning tree backbone to guarantee connectivity
    nodes = list(range(num_vertices))
    rng.shuffle(nodes)
    for i in range(1, num_vertices):
        u = nodes[i]
        v = nodes[rng.randrange(0, i)]
        a, b = (u, v) if u < v else (v, u)
        seen.add((a, b))
        wt = rng.randint(1, max_weight)
        etype = rng.choice(EDGE_TYPES)
        out.write(f"{u} {v} {wt} {etype}\n")

    # Additional random edges up to num_edges
    remaining = num_edges - (num_vertices - 1)
    attempts = 0
    max_possible = num_vertices * (num_vertices - 1) // 2
    target_total = min(num_edges, max_possible)
    remaining = target_total - (num_vertices - 1)

    while remaining > 0 and attempts < remaining * 10 + 1000:
        attempts += 1
        u = rng.randrange(0, num_vertices)
        v = rng.randrange(0, num_vertices)
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        wt = rng.randint(1, max_weight)
        etype = rng.choice(EDGE_TYPES)
        out.write(f"{u} {v} {wt} {etype}\n")
        remaining -= 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic weighted graphs.")
    parser.add_argument("-v", "--vertices", type=int, required=True, help="Number of vertices")
    parser.add_argument("-e", "--edges", type=int, required=True, help="Number of edges")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    parser.add_argument("-w", "--max-weight", type=int, default=1000, help="Max base edge weight")
    args = parser.parse_args()

    generate_graph(args.vertices, args.edges, args.seed, args.max_weight)


if __name__ == "__main__":
    main()
