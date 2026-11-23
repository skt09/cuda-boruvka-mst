#!/usr/bin/env python3
"""
Benchmark harness comparing Serial CPU vs CUDA GPU Boruvka's MST.
Generates synthetic graphs across multiple scales, runs both binaries (if present),
verifies output equivalence, and emits a Markdown summary + CSV report.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

SUITES = [
    ("sparse_10k",   10_000,   40_000,   101),
    ("sparse_50k",   50_000,   200_000,  102),
    ("sparse_100k",  100_000,  400_000,  103),
    ("medium_200k",  200_000,  1_000_000, 104),
    ("dense_2k",     2_000,    500_000,  105),
    ("dense_5k",     5_000,    2_000_000, 106),
]

KV_RE = re.compile(r"(\w+)=([^\s]+)")


def parse_bench_stderr(stderr_text: str) -> dict:
    metrics = {}
    for line in stderr_text.strip().splitlines():
        if line.startswith("ALGO="):
            for k, v in KV_RE.findall(line):
                metrics[k] = v
    return metrics


def run_binary(bin_path: Path, input_path: Path, runs: int) -> dict:
    times = []
    gpu_times = []
    last_out = ""
    last_metrics = {}

    for _ in range(runs):
        with input_path.open("rb") as fin:
            proc = subprocess.run(
                [str(bin_path), "--bench"],
                stdin=fin,
                capture_output=True,
                check=True,
            )
        last_out = proc.stdout.decode().strip()
        last_metrics = parse_bench_stderr(proc.stderr.decode())
        if "TIME_MS" in last_metrics:
            times.append(float(last_metrics["TIME_MS"]))
        if "GPU_MS" in last_metrics:
            gpu_times.append(float(last_metrics["GPU_MS"]))

    avg_ms = sum(times) / len(times) if times else 0.0
    avg_gpu_ms = sum(gpu_times) / len(gpu_times) if gpu_times else None
    return {
        "weight": last_out,
        "iters": last_metrics.get("ITERS", "?"),
        "time_ms": avg_ms,
        "gpu_ms": avg_gpu_ms,
        "csr_ms": float(last_metrics["CSR_MS"]) if "CSR_MS" in last_metrics else None,
        "boruvka_ms": float(last_metrics["BORUVKA_MS"]) if "BORUVKA_MS" in last_metrics else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Serial vs CUDA Boruvka benchmarks.")
    parser.add_argument("--runs", type=int, default=3, help="Repetitions per graph (default: 3)")
    parser.add_argument("--serial-bin", default="bin/boruvka_serial")
    parser.add_argument("--cuda-bin", default="bin/boruvka_cuda")
    parser.add_argument("--out-csv", default="results/benchmark.csv")
    args = parser.parse_args()

    serial_bin = Path(args.serial_bin)
    cuda_bin = Path(args.cuda_bin)
    has_serial = serial_bin.exists() and os.access(serial_bin, os.X_OK)
    has_cuda = cuda_bin.exists() and os.access(cuda_bin, os.X_OK)

    if not has_serial:
        print(f"Error: serial binary not found at {serial_bin}. Run 'make serial'.", file=sys.stderr)
        sys.exit(1)

    gen_dir = Path("tests/generated")
    gen_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, v, e, seed in SUITES:
        graph_file = gen_dir / f"{name}.txt"
        if not graph_file.exists():
            print(f"Generating {name} (V={v}, E={e})...", file=sys.stderr)
            with graph_file.open("w") as fout:
                subprocess.run(
                    [sys.executable, "scripts/generate_graph.py", "-v", str(v), "-e", str(e), "-s", str(seed)],
                    stdout=fout,
                    check=True,
                )

        s_res = run_binary(serial_bin, graph_file, args.runs)
        c_res = run_binary(cuda_bin, graph_file, args.runs) if has_cuda else None

        match = True
        speedup = None
        if c_res is not None:
            match = (s_res["weight"] == c_res["weight"])
            if c_res["time_ms"] > 0:
                speedup = s_res["time_ms"] / c_res["time_ms"]

        rows.append({
            "dataset": name,
            "V": v,
            "E": e,
            "serial_ms": f"{s_res['time_ms']:.3f}",
            "cuda_total_ms": f"{c_res['time_ms']:.3f}" if c_res else "N/A",
            "cuda_gpu_ms": f"{c_res['gpu_ms']:.3f}" if (c_res and c_res["gpu_ms"] is not None) else "N/A",
            "speedup": f"{speedup:.2f}x" if speedup is not None else "N/A",
            "verified": "PASS" if match else "FAIL",
        })

    # Write CSV
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print Markdown table
    print("\n| Dataset | V | E | Serial (ms) | CUDA Total (ms) | CUDA Kernel (ms) | Speedup | Verified |")
    print("|---|---:|---:|---:|---:|---:|---:|:---:|")
    for r in rows:
        print(
            f"| {r['dataset']} | {r['V']:,} | {r['E']:,} | {r['serial_ms']} | "
            f"{r['cuda_total_ms']} | {r['cuda_gpu_ms']} | {r['speedup']} | {r['verified']} |"
        )
    print(f"\nSaved CSV results to {args.out_csv}")


if __name__ == "__main__":
    main()
