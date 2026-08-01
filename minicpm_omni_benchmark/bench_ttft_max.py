#!/usr/bin/env python3
"""
Complete concurrent benchmark: TTFT + TPOT + throughput + max concurrency.

Uses llama-bench with -p (prompt) and -n (generation) to measure:
  - pp throughput -> TTFT = n_prompt / pp_throughput
  - tg throughput -> TPOT = 1000 / tg_throughput
  - aggregate throughput under concurrent load

Tests concurrency from 1 to 16 on single card and dual card.
Also tests max concurrency (when does OOM happen).
"""
import subprocess, json, time, os, statistics, re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BUILD_DIR = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL_F16 = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
MODEL_Q8  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
MODEL_Q4  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_0.gguf"
RESULTS_DIR = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PP_TOKENS = 256  # prompt length for TTFT measurement
TG_TOKENS = 256  # generation length for TPOT measurement

def run_bench(npu_id, model_path, pp, tg, repetitions=3):
    """Run llama-bench, return pp_throughput, tg_throughput, and derived TTFT/TPOT."""
    cmd = [
        f"{BUILD_DIR}/llama-bench",
        "-m", model_path,
        "-p", str(pp),
        "-n", str(tg),
        "-ngl", "99",
        "-r", str(repetitions),
        "-fa", "1",
        "-o", "json",
    ]
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(npu_id)
    env["LD_LIBRARY_PATH"] = f"{BUILD_DIR}:{env.get('LD_LIBRARY_PATH','')}"

    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)

    if result.returncode != 0:
        err = result.stderr[:200] if result.stderr else "unknown"
        if "failed to load" in err or "CANN" in err or "memory" in err.lower():
            return {"error": "OOM", "npu": npu_id}
        return {"error": err, "npu": npu_id}

    try:
        data = json.loads(result.stdout)
    except:
        return {"error": "json", "npu": npu_id}

    pp_ts, tg_ts = 0, 0
    for e in data:
        p, g = e.get("n_prompt", 0), e.get("n_gen", 0)
        ts = e.get("avg_ts", 0)
        if p > 0 and g == 0:
            pp_ts = ts
        elif p == 0 and g > 0:
            tg_ts = ts

    ttft_ms = (pp / pp_ts * 1000) if pp_ts > 0 else 0  # prefill time = TTFT
    tpot_ms = (1000 / tg_ts) if tg_ts > 0 else 0

    return {
        "npu": npu_id,
        "pp_tps": pp_ts,
        "tg_tps": tg_ts,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
    }

def benchmark_concurrent(npu_ids, num_processes, model_path, pp=PP_TOKENS, tg=TG_TOKENS, label=""):
    """Run N concurrent llama-bench processes, measure TTFT/TPOT/throughput."""
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=num_processes) as pool:
        futures = {}
        for i in range(num_processes):
            npu = npu_ids[i % len(npu_ids)]
            fut = pool.submit(run_bench, npu, model_path, pp, tg, 3)
            futures[fut] = (i, npu)

        for fut in as_completed(futures):
            idx, npu = futures[fut]
            r = fut.result()
            r["task_idx"] = idx
            results.append(r)

    t1 = time.time()
    wall = t1 - t0
    valid = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    if not valid:
        return {"label": label, "num_processes": num_processes, "error": "all_failed",
                "wall_time": wall, "error_count": len(errors)}

    pp_vals = [r["pp_tps"] for r in valid]
    tg_vals = [r["tg_tps"] for r in valid]
    ttft_vals = [r["ttft_ms"] for r in valid]
    tpot_vals = [r["tpot_ms"] for r in valid]

    # Aggregate throughput: sum of individual tg throughputs
    agg_tg = sum(tg_vals)
    # For TTFT under load: the prefill of each request is affected by others
    # Each request's TTFT = its own prefill time (since processes run independently)
    # But under contention, prefill takes longer
    mean_ttft = statistics.mean(ttft_vals)
    max_ttft = max(ttft_vals)
    mean_tpot = statistics.mean(tpot_vals)
    max_tpot = max(tpot_vals)

    print(f"  [{label}] procs={num_processes} NPUs={npu_ids} ok={len(valid)}/{num_processes}")
    print(f"    TTFT: mean={mean_ttft:.1f}ms max={max_ttft:.1f}ms")
    print(f"    TPOT: mean={mean_tpot:.1f}ms max={max_tpot:.1f}ms")
    print(f"    Agg TG: {agg_tg:.1f} tok/s | Agg PP: {sum(pp_vals):.1f} tok/s")
    if errors:
        print(f"    Errors: {len(errors)} (OOM/CANN)")

    return {
        "label": label,
        "npu_ids": npu_ids,
        "num_processes": num_processes,
        "success": len(valid),
        "failed": len(errors),
        "pp_tokens": pp,
        "tg_tokens": tg,
        "ttft_mean_ms": mean_ttft,
        "ttft_max_ms": max_ttft,
        "tpot_mean_ms": mean_tpot,
        "tpot_max_ms": max_tpot,
        "aggregate_tg_tps": agg_tg,
        "aggregate_pp_tps": sum(pp_vals),
        "wall_time_s": wall,
        "per_process": [{"npu": r["npu"], "pp_tps": r["pp_tps"], "tg_tps": r["tg_tps"],
                          "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"]} for r in valid],
    }

def main():
    print("=" * 84)
    print("  Complete Concurrent Benchmark: TTFT + TPOT + Throughput + Max Concurrency")
    print("  F16+FA, pp=256, tg=256, Ascend 910B2")
    print("=" * 84)

    all_results = []

    # ── Phase 1: Baseline (single process) ──
    print("\n  Phase 1: Baseline (single process, NPU 2)")
    r = run_bench(2, MODEL_F16, PP_TOKENS, TG_TOKENS, repetitions=5)
    if "error" not in r:
        print(f"    TTFT={r['ttft_ms']:.1f}ms | TPOT={r['tpot_ms']:.1f}ms | TG={r['tg_tps']:.1f} tok/s | PP={r['pp_tps']:.1f} tok/s")
        all_results.append({"test": "baseline", "num_processes": 1, "npu_ids": [2], **r})

    # ── Phase 2: Single card concurrent (1-8) ──
    print("\n  Phase 2: Single card concurrent (NPU 2, F16)")
    for n in [2, 4, 6, 8]:
        r = benchmark_concurrent([2], n, MODEL_F16, label=f"1card-F16-conc{n}")
        all_results.append({"test": f"1card_F16_conc{n}", **r})

    # ── Phase 3: Dual card concurrent (2-16) ──
    print("\n  Phase 3: Dual card concurrent (NPU 2+5, F16)")
    for n in [2, 4, 6, 8, 12, 16]:
        r = benchmark_concurrent([2, 5], n, MODEL_F16, label=f"2card-F16-conc{n}")
        all_results.append({"test": f"2card_F16_conc{n}", **r})

    # ── Phase 4: Max concurrency with smaller models ──
    print("\n  Phase 4: Max concurrency with Q8_0 (8.2GB, allows more procs)")
    for n in [8, 12, 16]:
        r = benchmark_concurrent([2, 5], n, MODEL_Q8, label=f"2card-Q8-conc{n}")
        all_results.append({"test": f"2card_Q8_conc{n}", **r})

    print("\n  Phase 5: Max concurrency with Q4_0 (4.5GB, max procs)")
    for n in [12, 16, 24]:
        r = benchmark_concurrent([2, 5], n, MODEL_Q4, label=f"2card-Q4-conc{n}")
        all_results.append({"test": f"2card_Q4_conc{n}", **r})

    # ── Summary ──
    print("\n" + "=" * 84)
    print("  Summary: TTFT + TPOT + Throughput")
    print("=" * 84)
    print(f"  {'Test':<25} {'Procs':>5} {'OK':>4} {'TTFT avg':>9} {'TTFT max':>9} {'TPOT avg':>9} {'TPOT max':>9} {'Agg TG':>9} {'Speedup':>8}")
    print(f"  {'-'*25} {'-'*5} {'-'*4} {'-'*9} {'-'*9} {'-'*9} {'-'*9} {'-'*9} {'-'*8}")

    base_tg = 0
    for r in all_results:
        if r.get("test") == "baseline":
            base_tg = r.get("tg_tps", 0)
            print(f"  {'baseline':<25} {1:>5} {1:>4} {r.get('ttft_ms',0):>9.1f} {r.get('ttft_ms',0):>9.1f} {r.get('tpot_ms',0):>9.1f} {r.get('tpot_ms',0):>9.1f} {r.get('tg_tps',0):>9.1f} {'1.0x':>8}")
            break

    for r in all_results:
        test = r.get("test", "?")
        if test == "baseline" or "error" in r:
            if test != "baseline" and "error" in r:
                nproc = r.get("num_processes", 0)
                print(f"  {test:<25} {nproc:>5} {0:>4} {'FAILED':>9}")
            continue
        nproc = r.get("num_processes", 0)
        ok = r.get("success", r.get("success", 0))
        if ok == 0: continue
        ttft_m = r.get("ttft_mean_ms", 0)
        ttft_x = r.get("ttft_max_ms", 0)
        tpot_m = r.get("tpot_mean_ms", 0)
        tpot_x = r.get("tpot_max_ms", 0)
        agg = r.get("aggregate_tg_tps", 0)
        speedup = agg / base_tg if base_tg > 0 else 0
        print(f"  {test:<25} {nproc:>5} {ok:>4} {ttft_m:>9.1f} {ttft_x:>9.1f} {tpot_m:>9.1f} {tpot_x:>9.1f} {agg:>9.1f} {speedup:>7.1f}x")

    out_file = RESULTS_DIR / "ttft_tpot_concurrent_full.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Saved: {out_file}")
    print("=" * 84)

if __name__ == "__main__":
    main()
