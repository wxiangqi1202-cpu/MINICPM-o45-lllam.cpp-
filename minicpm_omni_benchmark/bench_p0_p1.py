#!/usr/bin/env python3
"""
P0: dual-card data parallel — two NPUs each run independent llama-bench
P1: single-card concurrent — multiple llama-bench on same NPU
"""
import subprocess, json, time, os, statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BUILD_DIR = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
RESULTS_DIR = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def run_bench(npu_id, n_gen=256, repetitions=3):
    cmd = [
        f"{BUILD_DIR}/llama-bench",
        "-m", MODEL,
        "-n", str(n_gen),
        "-p", "0",
        "-ngl", "99",
        "-r", str(repetitions),
        "-fa", "1",
        "-o", "json",
    ]
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(npu_id)
    env["LD_LIBRARY_PATH"] = f"{BUILD_DIR}:{env.get('LD_LIBRARY_PATH','')}"

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    t1 = time.time()

    if result.returncode != 0:
        return {"error": result.stderr[:300], "npu": npu_id}

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": "json parse", "npu": npu_id, "raw": result.stdout[:200]}

    tg_ts = 0
    for e in data:
        if e.get("n_gen", 0) > 0 and e.get("n_prompt", 0) == 0:
            tg_ts = e.get("avg_ts", 0)
            break

    return {
        "npu": npu_id,
        "tg_tps": tg_ts,
        "tpot_ms": 1000 / tg_ts if tg_ts > 0 else 0,
        "wall_time": t1 - t0,
    }

def benchmark_concurrent(npu_ids, num_processes, n_gen=256, label=""):
    print(f"\n  [{label}] NPUs={npu_ids}, processes={num_processes}, n_gen={n_gen}")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=num_processes) as pool:
        futures = {}
        for i in range(num_processes):
            npu = npu_ids[i % len(npu_ids)]
            fut = pool.submit(run_bench, npu, n_gen, 3)
            futures[fut] = (i, npu)
        for fut in as_completed(futures):
            idx, npu = futures[fut]
            r = fut.result()
            r["task_idx"] = idx
            results.append(r)
            if "error" in r:
                print(f"    Task {idx} (NPU {npu}): ERROR - {r['error'][:60]}")
            else:
                print(f"    Task {idx} (NPU {npu}): tg={r['tg_tps']:.1f} tok/s, TPOT={r['tpot_ms']:.1f}ms")
    t1 = time.time()
    wall = t1 - t0
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {"label": label, "error": "all failed", "wall_time": wall}
    total_tg = sum(r["tg_tps"] for r in valid)
    tpots = [r["tpot_ms"] for r in valid]
    mean_tpot = statistics.mean(tpots) if tpots else 0
    max_tpot = max(tpots) if tpots else 0
    print(f"    -> Aggregate TG: {total_tg:.1f} tok/s ({num_processes} procs)")
    print(f"    -> Mean TPOT: {mean_tpot:.1f}ms, Max TPOT: {max_tpot:.1f}ms")
    print(f"    -> Wall time: {wall:.1f}s")
    return {
        "label": label, "npu_ids": npu_ids, "num_processes": num_processes,
        "n_gen": n_gen, "aggregate_tg_tps": total_tg,
        "mean_tpot_ms": mean_tpot, "max_tpot_ms": max_tpot,
        "wall_time_s": wall,
        "per_process": [{"npu": r["npu"], "tg_tps": r["tg_tps"], "tpot_ms": r["tpot_ms"]} for r in valid],
    }

def main():
    print("=" * 80)
    print("  P0+P1 Concurrent Benchmark — F16+FA on Ascend 910B2")
    print("=" * 80)
    all_results = []

    # Phase 1: Baseline
    print("\n  Phase 1: Single process baseline (NPU 2)")
    r = run_bench(2, n_gen=256, repetitions=5)
    if "error" not in r:
        print(f"    tg256: {r['tg_tps']:.1f} tok/s, TPOT: {r['tpot_ms']:.1f}ms")
        all_results.append({"test": "baseline_single", "num_processes": 1, **r})
    else:
        print(f"    ERROR: {r.get('error','')}")

    # Phase 2: P1 single card concurrent
    print("\n  Phase 2: P1 Single card concurrent (NPU 2)")
    for n in [2, 4, 8]:
        r = benchmark_concurrent([2], n, n_gen=256, label=f"P1-conc{n}")
        all_results.append({"test": f"p1_concurrent_{n}", **r})

    # Phase 3: P0 dual card data parallel
    print("\n  Phase 3: P0 Dual card data parallel (NPU 2+5)")
    for n in [2, 4, 8]:
        r = benchmark_concurrent([2, 5], n, n_gen=256, label=f"P0-dual-conc{n}")
        all_results.append({"test": f"p0_dual_concurrent_{n}", **r})

    # Summary
    print("\n" + "=" * 80)
    print("  Summary")
    print("=" * 80)
    print(f"  {'Test':<25} {'Procs':>5} {'NPU(s)':>8} {'Agg TG':>10} {'TPOT avg':>10} {'TPOT max':>10} {'Speedup':>8}")
    print(f"  {'-'*25} {'-'*5} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    base_tg = 0
    for r in all_results:
        if r.get("test") == "baseline_single":
            base_tg = r.get("tg_tps", 0)
            print(f"  {'baseline_single':<25} {1:>5} {'2':>8} {r.get('tg_tps',0):>10.1f} {r.get('tpot_ms',0):>10.1f} {r.get('tpot_ms',0):>10.1f} {'1.0x':>8}")
            break
    for r in all_results:
        test = r.get("test", "?")
        if "baseline" in test or "error" in r:
            continue
        nproc = r.get("num_processes", 0)
        npus = r.get("npu_ids", [])
        npu_str = "+".join(str(n) for n in npus)
        agg = r.get("aggregate_tg_tps", 0)
        mean_t = r.get("mean_tpot_ms", 0)
        max_t = r.get("max_tpot_ms", 0)
        speedup = agg / base_tg if base_tg > 0 else 0
        print(f"  {test:<25} {nproc:>5} {npu_str:>8} {agg:>10.1f} {mean_t:>10.1f} {max_t:>10.1f} {speedup:>7.1f}x")

    out_file = RESULTS_DIR / "p0_p1_concurrent_benchmark.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Saved: {out_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()
