#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-bin/boruvka_serial}"
INPUT_DIR="${2:-../cs6023_a3/input}"
OUTPUT_DIR="${3:-../cs6023_a3/output}"

if [ ! -x "$BIN" ]; then
    echo "Error: binary '$BIN' not found or not executable."
    exit 1
fi

passed=0
failed=0

for infile in "$INPUT_DIR"/*; do
    name=$(basename "$infile")
    outfile="$OUTPUT_DIR/$name"
    if [ ! -f "$outfile" ]; then
        continue
    fi

    expected=$(tr -d '[:space:]' < "$outfile")
    actual_and_bench=$("$BIN" --bench < "$infile" 2>&1 >/dev/null || true)
    actual=$("$BIN" < "$infile" | tr -d '[:space:]')

    if [ "$actual" = "$expected" ]; then
        echo "[PASS] Test $name | expected=$expected actual=$actual | $actual_and_bench"
        passed=$((passed + 1))
    else
        echo "[FAIL] Test $name | expected=$expected actual=$actual"
        failed=$((failed + 1))
    fi
done

echo "----------------------------------------"
echo "Passed: $passed, Failed: $failed"
[ "$failed" -eq 0 ]
