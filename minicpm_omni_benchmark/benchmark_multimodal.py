#!/usr/bin/env python3
"""
MiniCPM-o 4.5 Multimodal Inference Benchmark
=============================================
Measures TTFT, TPOT, throughput and latency for multimodal (image+text)
inference via vLLM-Ascend OpenAI-compatible API.

Environment: Ascend 910B2 + vLLM-Ascend + MiniCPM-o-4_5 (W8A8)

Usage:
  python3 benchmark_multimodal.py --mode single
  python3 benchmark_multimodal.py --mode concurrent --concurrency 4
  python3 benchmark_multimodal.py --mode sweep
"""

import argparse
import base64
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# ── Configuration ──────────────────────────────────────────────
SERVER_URL = os.environ.get("VLLM_URL", "http://localhost:8080")
MODEL_NAME = os.environ.get("MODEL_NAME", "MiniCPM-o-4_5")
ASSETS_DIR = Path(os.environ.get(
    "ASSETS_DIR",
    "/mnt/nvme1/wxq/MINICPM/models/MiniCPM-o-4_5/assets"
))
RESULTS_DIR = Path("/mnt/nvme1/wxq/minicpm_omni_benchmark/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Test images (png files in assets)
TEST_IMAGES = sorted(ASSETS_DIR.glob("*.png"))

# Prompt variants for diverse testing
TEXT_PROMPTS = [
    "请描述这张图片",
    "What do you see in this image?",
    "详细分析图片中的场景和物体",
    "List all objects you can identify in this image.",
]

# ── Helpers ────────────────────────────────────────────────────

def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def build_payload(img_b64: str, prompt: str, max_tokens: int,
                  stream: bool = True, temperature: float = 0.0):
    return {
        "model": MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ]
        }],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
        "stream_options": {"include_usage": True} if stream else None,
    }


def percentile(data, pct):
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * pct / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def fmt_stats(name, values, unit="ms"):
    if not values:
        return f"  {name}: N/A"
    return (f"  {name}: mean={statistics.mean(values):.1f} "
            f"median={statistics.median(values):.1f} "
            f"p99={percentile(values,99):.1f} "
            f"std={statistics.stdev(values):.1f}" if len(values) > 1
            else f"  {name}: {values[0]:.1f}") + f" {unit}"


# ── Single request (streaming) ────────────────────────────────

def single_request(img_b64, prompt, max_tokens=256):
    """Returns dict with ttft, tpot, throughput, total_time, output_tokens."""
    payload = build_payload(img_b64, prompt, max_tokens, stream=True)

    t_start = time.perf_counter()
    ttft = None
    first_token_time = None
    token_times = []
    output_text = ""
    usage = {}

    resp = requests.post(
        f"{SERVER_URL}/v1/chat/completions",
        json=payload, stream=True, timeout=300
    )
    if resp.status_code != 200:
        return {"error": resp.text[:200], "status": resp.status_code}

    for line in resp.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if not line.startswith("data: "):
            continue
        data_str = line[6:]
        if data_str.strip() == "[DONE]":
            break
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if data.get("usage"):
            usage = data["usage"]

        choices = data.get("choices", [])
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        content = delta.get("content", "")
        if content:
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t_start
                first_token_time = now
            token_times.append(now)
            output_text += content

    t_end = time.perf_counter()
    total_time = t_end - t_start

    output_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)

    if token_times and ttft:
        decode_time = t_end - first_token_time
        n_decoded = len(token_times)
        tpot = decode_time / max(n_decoded - 1, 1) if n_decoded > 1 else 0
        throughput = output_tokens / total_time if total_time > 0 else 0
    else:
        tpot = 0
        throughput = 0

    return {
        "ttft_ms": ttft * 1000 if ttft else 0,
        "tpot_ms": tpot * 1000,
        "total_time_s": total_time,
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "throughput_toks": throughput,
        "output_preview": output_text[:100],
        "status": 200,
    }


# ── Benchmark modes ───────────────────────────────────────────

def bench_single(args):
    """Single-request latency benchmark across all images."""
    print(f"\n{'='*60}")
    print("  Single-Request Multimodal Benchmark")
    print(f"{'='*60}")
    print(f"  Server: {SERVER_URL}")
    print(f"  Model:  {MODEL_NAME}")
    print(f"  Images: {len(TEST_IMAGES)}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Repetitions: {args.repeats}")
    print(f"{'='*60}\n")

    # Warmup
    print("[Warmup] Sending 2 warmup requests...")
    img_b64 = encode_image(str(TEST_IMAGES[0]))
    for _ in range(2):
        r = single_request(img_b64, "hi", max_tokens=16)
        if "error" in r:
            print(f"  Warmup error: {r}")
            return
    print("  Warmup done.\n")

    all_results = []
    for img_path in TEST_IMAGES:
        img_b64 = encode_image(str(img_path))
        for prompt in TEXT_PROMPTS[:2]:  # 2 prompts per image
            for rep in range(args.repeats):
                r = single_request(img_b64, prompt, args.max_tokens)
                r["image"] = img_path.name
                r["prompt"] = prompt
                r["rep"] = rep
                all_results.append(r)
                if "error" in r:
                    print(f"  ERROR ({img_path.name}): {r['error']}")
                else:
                    print(f"  {img_path.name:20s} | TTFT={r['ttft_ms']:6.1f}ms "
                          f"TPOT={r['tpot_ms']:5.1f}ms "
                          f"toks={r['output_tokens']:4d} "
                          f"thrpt={r['throughput_toks']:5.1f}tok/s "
                          f"total={r['total_time_s']:.2f}s")

    # Aggregate
    valid = [r for r in all_results if "error" not in r]
    if not valid:
        print("\nNo valid results!")
        return

    ttfts = [r["ttft_ms"] for r in valid]
    tpots = [r["tpot_ms"] for r in valid]
    throughputs = [r["throughput_toks"] for r in valid]
    total_times = [r["total_time_s"] for r in valid]

    print(f"\n{'─'*60}")
    print("  Summary (Single-Request)")
    print(f"{'─'*60}")
    print(fmt_stats("TTFT", ttfts))
    print(fmt_stats("TPOT", tpots))
    print(fmt_stats("Throughput", throughputs, "tok/s"))
    print(fmt_stats("Total Latency", total_times, "s"))
    print(f"  Total requests: {len(valid)}")
    print(f"  Avg output tokens: {statistics.mean([r['output_tokens'] for r in valid]):.0f}")

    result = {
        "mode": "single",
        "server": SERVER_URL,
        "model": MODEL_NAME,
        "max_tokens": args.max_tokens,
        "num_requests": len(valid),
        "ttft_ms": {"mean": statistics.mean(ttfts), "median": statistics.median(ttfts),
                     "p99": percentile(ttfts, 99), "std": statistics.stdev(ttfts) if len(ttfts) > 1 else 0},
        "tpot_ms": {"mean": statistics.mean(tpots), "median": statistics.median(tpots),
                     "p99": percentile(tpots, 99), "std": statistics.stdev(tpots) if len(tpots) > 1 else 0},
        "throughput_toks": {"mean": statistics.mean(throughputs), "median": statistics.median(throughputs),
                            "p99": percentile(throughputs, 99)},
        "total_latency_s": {"mean": statistics.mean(total_times), "median": statistics.median(total_times)},
        "details": all_results,
    }
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"multimodal_single_{ts}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to: {out_file}")


def bench_concurrent(args):
    """Concurrent request benchmark for throughput measurement."""
    concurrency = args.concurrency
    num_requests = args.num_prompts

    print(f"\n{'='*60}")
    print("  Concurrent Multimodal Benchmark")
    print(f"{'='*60}")
    print(f"  Server: {SERVER_URL}")
    print(f"  Model:  {MODEL_NAME}")
    print(f"  Concurrency: {concurrency}")
    print(f"  Total requests: {num_requests}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Request rate: {args.request_rate} req/s")
    print(f"{'='*60}\n")

    # Prepare request payloads
    images_b64 = [encode_image(str(p)) for p in TEST_IMAGES]
    if not images_b64:
        print("No test images found!")
        return

    requests_list = []
    for i in range(num_requests):
        img = images_b64[i % len(images_b64)]
        prompt = TEXT_PROMPTS[i % len(TEXT_PROMPTS)]
        requests_list.append((img, prompt))

    # Warmup
    print("[Warmup] 2 warmup requests...")
    single_request(images_b64[0], "hi", max_tokens=16)
    print("  Done.\n")

    print(f"Sending {num_requests} requests with concurrency={concurrency}...\n")

    results = []
    t_global_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for i, (img, prompt) in enumerate(requests_list):
            # Rate limiting
            if args.request_rate > 0 and i > 0:
                time.sleep(1.0 / args.request_rate)
            fut = pool.submit(single_request, img, prompt, args.max_tokens)
            futures[fut] = i

        for fut in as_completed(futures):
            idx = futures[fut]
            r = fut.result()
            r["request_idx"] = idx
            results.append(r)
            if "error" in r:
                print(f"  [{idx:3d}] ERROR: {r['error'][:80]}")
            else:
                print(f"  [{idx:3d}] TTFT={r['ttft_ms']:6.1f}ms "
                      f"TPOT={r['tpot_ms']:5.1f}ms "
                      f"toks={r['output_tokens']:4d} "
                      f"thrpt={r['throughput_toks']:5.1f}tok/s")

    t_global_end = time.perf_counter()
    wall_time = t_global_end - t_global_start

    valid = [r for r in results if "error" not in r]
    if not valid:
        print("\nNo valid results!")
        return

    ttfts = [r["ttft_ms"] for r in valid]
    tpots = [r["tpot_ms"] for r in valid]
    total_output = sum(r["output_tokens"] for r in valid)
    total_input = sum(r["prompt_tokens"] for r in valid)

    print(f"\n{'─'*60}")
    print("  Summary (Concurrent)")
    print(f"{'─'*60}")
    print(fmt_stats("TTFT", ttfts))
    print(fmt_stats("TPOT", tpots))
    print(f"  Wall time: {wall_time:.2f}s")
    print(f"  Total output tokens: {total_output}")
    print(f"  Total input tokens: {total_input}")
    print(f"  Request throughput: {len(valid)/wall_time:.2f} req/s")
    print(f"  Output throughput: {total_output/wall_time:.1f} tok/s")
    print(f"  Total token throughput: {(total_output+total_input)/wall_time:.1f} tok/s")
    print(f"  Successful requests: {len(valid)}/{num_requests}")

    result = {
        "mode": "concurrent",
        "server": SERVER_URL,
        "model": MODEL_NAME,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "max_tokens": args.max_tokens,
        "request_rate": args.request_rate,
        "wall_time_s": wall_time,
        "completed": len(valid),
        "failed": num_requests - len(valid),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput": len(valid) / wall_time,
        "output_throughput": total_output / wall_time,
        "total_token_throughput": (total_output + total_input) / wall_time,
        "ttft_ms": {"mean": statistics.mean(ttfts), "median": statistics.median(ttfts),
                     "p99": percentile(ttfts, 99), "std": statistics.stdev(ttfts) if len(ttfts) > 1 else 0},
        "tpot_ms": {"mean": statistics.mean(tpots), "median": statistics.median(tpots),
                     "p99": percentile(tpots, 99), "std": statistics.stdev(tpots) if len(tpots) > 1 else 0},
        "details": results,
    }
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"multimodal_concurrent_c{concurrency}_{ts}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to: {out_file}")


def bench_sweep(args):
    """Sweep different max_tokens and concurrency settings."""
    print(f"\n{'='*60}")
    print("  Sweep Benchmark (max_tokens x concurrency)")
    print(f"{'='*60}\n")

    token_sweeps = [64, 128, 256, 512]
    concurrency_sweeps = [1, 2, 4, 8]

    sweep_results = []
    img_b64 = encode_image(str(TEST_IMAGES[0]))

    for max_tok in token_sweeps:
        for conc in concurrency_sweeps:
            num_req = max(conc * 4, 8)
            print(f"\n>>> max_tokens={max_tok}, concurrency={conc}, requests={num_req}")

            requests_list = [(img_b64, TEXT_PROMPTS[i % len(TEXT_PROMPTS)])
                             for i in range(num_req)]

            t_start = time.perf_counter()
            results = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futures = {pool.submit(single_request, img, p, max_tok): i
                           for i, (img, p) in enumerate(requests_list)}
                for fut in as_completed(futures):
                    r = fut.result()
                    results.append(r)

            t_end = time.perf_counter()
            wall = t_end - t_start

            valid = [r for r in results if "error" not in r]
            if not valid:
                print(f"  All failed!")
                continue

            ttfts = [r["ttft_ms"] for r in valid]
            tpots = [r["tpot_ms"] for r in valid]
            total_out = sum(r["output_tokens"] for r in valid)

            entry = {
                "max_tokens": max_tok,
                "concurrency": conc,
                "num_requests": num_req,
                "wall_time_s": wall,
                "completed": len(valid),
                "mean_ttft_ms": statistics.mean(ttfts),
                "median_ttft_ms": statistics.median(ttfts),
                "p99_ttft_ms": percentile(ttfts, 99),
                "mean_tpot_ms": statistics.mean(tpots),
                "median_tpot_ms": statistics.median(tpots),
                "total_output_tokens": total_out,
                "output_throughput": total_out / wall if wall > 0 else 0,
                "request_throughput": len(valid) / wall if wall > 0 else 0,
            }
            sweep_results.append(entry)
            print(f"  TTFT={entry['mean_ttft_ms']:.1f}ms  "
                  f"TPOT={entry['mean_tpot_ms']:.1f}ms  "
                  f"out_thrpt={entry['output_throughput']:.1f}tok/s  "
                  f"req_thrpt={entry['request_throughput']:.2f}req/s")

    # Print table
    print(f"\n{'='*80}")
    print(f"  {'max_tok':>7} {'conc':>4} {'reqs':>4} {'TTFT(ms)':>8} "
          f"{'TPOT(ms)':>8} {'out_tok/s':>9} {'req/s':>6}")
    print(f"  {'─'*7} {'─'*4} {'─'*4} {'─'*8} {'─'*8} {'─'*9} {'─'*6}")
    for e in sweep_results:
        print(f"  {e['max_tokens']:>7} {e['concurrency']:>4} {e['num_requests']:>4} "
              f"{e['mean_ttft_ms']:>8.1f} {e['mean_tpot_ms']:>8.1f} "
              f"{e['output_throughput']:>9.1f} {e['request_throughput']:>6.2f}")

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"multimodal_sweep_{ts}.json"
    with open(out_file, "w") as f:
        json.dump(sweep_results, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to: {out_file}")


# ── Main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MiniCPM-o 4.5 Multimodal Benchmark"
    )
    parser.add_argument("--mode", choices=["single", "concurrent", "sweep"],
                        default="single", help="Benchmark mode")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Max output tokens per request")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Repetitions per image-prompt combo (single mode)")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Concurrent requests (concurrent mode)")
    parser.add_argument("--num-prompts", type=int, default=20,
                        help="Total requests (concurrent mode)")
    parser.add_argument("--request-rate", type=float, default=0,
                        help="Request rate in req/s, 0=burst (concurrent mode)")
    args = parser.parse_args()

    # Health check
    try:
        resp = requests.get(f"{SERVER_URL}/v1/models", timeout=10)
        if resp.status_code != 200:
            print(f"Server health check failed: {resp.status_code}")
            sys.exit(1)
        print(f"Server OK: {resp.json()['data'][0]['id']}")
    except Exception as e:
        print(f"Cannot connect to server at {SERVER_URL}: {e}")
        sys.exit(1)

    if not TEST_IMAGES:
        print(f"No test images found in {ASSETS_DIR}")
        sys.exit(1)

    print(f"Found {len(TEST_IMAGES)} test images: "
          + ", ".join(p.name for p in TEST_IMAGES))

    if args.mode == "single":
        bench_single(args)
    elif args.mode == "concurrent":
        bench_concurrent(args)
    elif args.mode == "sweep":
        bench_sweep(args)


if __name__ == "__main__":
    main()
