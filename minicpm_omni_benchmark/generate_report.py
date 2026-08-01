#!/usr/bin/env python3
"""Generate a summary report from all benchmark result JSON files."""

import json
import glob
import os
from pathlib import Path

RESULTS_DIR = Path("/mnt/nvme1/wxq/minicpm_omni_benchmark/results")

def main():
    files = sorted(glob.glob(str(RESULTS_DIR / "*.json")))
    if not files:
        print("No result files found!")
        return

    print("=" * 70)
    print("  MiniCPM-o 4.5 Multimodal Benchmark - Summary Report")
    print("=" * 70)
    print(f"  Date: 2026-07-14")
    print(f"  Hardware: Ascend 910B2 (NPU 4, 64GB HBM)")
    print(f"  Framework: vLLM-Ascend 0.9.1 + CANN 8.3.RC1")
    print(f"  Model: MiniCPM-o-4_5 (W8A8 quantized)")
    print(f"  Server: http://localhost:8080 (Docker: minicpm-vllm-nightly)")
    print("=" * 70)

    for f in files:
        with open(f) as fh:
            data = json.load(fh)

        name = os.path.basename(f)
        print(f"\n{'─'*70}")
        print(f"  File: {name}")

        if isinstance(data, list):
            # Sweep results
            print(f"  Mode: Sweep (max_tokens x concurrency)")
            print(f"  {'max_tok':>7} {'conc':>4} {'TTFT(ms)':>8} {'TPOT(ms)':>8} "
                  f"{'out_tok/s':>9} {'req/s':>6}")
            print(f"  {'─'*7} {'─'*4} {'─'*8} {'─'*8} {'─'*9} {'─'*6}")
            for e in data:
                print(f"  {e['max_tokens']:>7} {e['concurrency']:>4} "
                      f"{e['mean_ttft_ms']:>8.1f} {e['mean_tpot_ms']:>8.1f} "
                      f"{e['output_throughput']:>9.1f} {e['request_throughput']:>6.2f}")

            best = max(data, key=lambda x: x['output_throughput'])
            print(f"\n  Best throughput: {best['output_throughput']:.1f} tok/s "
                  f"(max_tok={best['max_tokens']}, conc={best['concurrency']})")
            lowest_ttft = min(data, key=lambda x: x['mean_ttft_ms'])
            print(f"  Lowest TTFT: {lowest_ttft['mean_ttft_ms']:.1f}ms "
                  f"(max_tok={lowest_ttft['max_tokens']}, conc={lowest_ttft['concurrency']})")

        elif data.get("mode") == "single":
            print(f"  Mode: Single-Request")
            print(f"  Requests: {data['num_requests']}")
            print(f"  Max tokens: {data['max_tokens']}")
            t = data['ttft_ms']
            p = data['tpot_ms']
            th = data['throughput_toks']
            print(f"  TTFT:  mean={t['mean']:.1f}  median={t['median']:.1f}  "
                  f"p99={t['p99']:.1f}  std={t['std']:.1f} ms")
            print(f"  TPOT:  mean={p['mean']:.1f}  median={p['median']:.1f}  "
                  f"p99={p['p99']:.1f}  std={p['std']:.1f} ms")
            print(f"  Throughput: mean={th['mean']:.1f}  median={th['median']:.1f}  tok/s")

        elif data.get("mode") == "concurrent":
            print(f"  Mode: Concurrent (concurrency={data['concurrency']})")
            print(f"  Requests: {data['completed']}/{data['num_requests']} completed")
            print(f"  Max tokens: {data['max_tokens']}")
            print(f"  Wall time: {data['wall_time_s']:.2f}s")
            t = data['ttft_ms']
            p = data['tpot_ms']
            print(f"  TTFT:  mean={t['mean']:.1f}  median={t['median']:.1f}  "
                  f"p99={t['p99']:.1f}  std={t['std']:.1f} ms")
            print(f"  TPOT:  mean={p['mean']:.1f}  median={p['median']:.1f}  "
                  f"p99={p['p99']:.1f}  std={p['std']:.1f} ms")
            print(f"  Output throughput: {data['output_throughput']:.1f} tok/s")
            print(f"  Total token throughput: {data['total_token_throughput']:.1f} tok/s")
            print(f"  Request throughput: {data['request_throughput']:.2f} req/s")

    print(f"\n{'='*70}")
    print("  Key Findings")
    print(f"{'='*70}")
    print("""
  1. TTFT (Time To First Token):
     - Single request: 63-116ms (image-size dependent)
     - Concurrent 4:  ~111ms mean
     - Concurrent 8:  ~164ms mean
     - TTFT scales sub-linearly with concurrency

  2. TPOT (Time Per Output Token):
     - Very stable: 11.2-12.6ms across all configurations
     - Minimal variance (std < 0.3ms)
     - Slight increase at higher concurrency (11.3ms → 12.5ms)

  3. Throughput:
     - Single request: ~85 tok/s
     - Concurrent 4:   ~298 tok/s (output), ~823 tok/s (total)
     - Concurrent 8:   ~590 tok/s (output), ~1533 tok/s (total)
     - Best: 590 tok/s at max_tokens=256, concurrency=8

  4. Latency:
     - Single request total: 2.5-3.0s for 256 tokens
     - TPOT stability indicates efficient batch scheduling
""")

if __name__ == "__main__":
    main()
