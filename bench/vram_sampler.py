#!/usr/bin/env python3
"""Sample GPU stats via nvidia-smi at a fixed interval and append to CSV.

Stops cleanly on SIGINT/SIGTERM. Designed to run alongside a benchmark:

    python3 bench/vram_sampler.py --out results/vram_granite.csv --interval 0.25 &
    SAMPLER=$!
    ./docker/run.sh trtllm-bench ...
    kill $SAMPLER

Columns: ts_unix, gpu_index, mem_used_mib, mem_total_mib, util_gpu_pct,
util_mem_pct, power_w, temp_c, sm_clock_mhz, mem_clock_mhz.
"""
from __future__ import annotations

import argparse
import csv
import signal
import subprocess
import sys
import time
from pathlib import Path

QUERY = ",".join([
    "index",
    "memory.used",
    "memory.total",
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
])

HEADER = [
    "ts_unix", "gpu_index", "mem_used_mib", "mem_total_mib",
    "util_gpu_pct", "util_mem_pct", "power_w", "temp_c",
    "sm_clock_mhz", "mem_clock_mhz",
]


def sample() -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    rows = []
    ts = f"{time.time():.3f}"
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        rows.append([ts, *parts])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="CSV output path")
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--gpu", type=int, default=None, help="filter to a single GPU index")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()

    stop = False
    def handler(_sig, _frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

    with out_path.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(HEADER)
        peak_mib = 0
        n = 0
        while not stop:
            try:
                for row in sample():
                    if args.gpu is not None and int(row[1]) != args.gpu:
                        continue
                    w.writerow(row)
                    peak_mib = max(peak_mib, int(row[2]))
                    n += 1
                f.flush()
            except subprocess.CalledProcessError as e:
                print(f"nvidia-smi failed: {e}", file=sys.stderr)
            time.sleep(args.interval)
        print(f"vram_sampler: {n} samples, peak {peak_mib} MiB -> {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
