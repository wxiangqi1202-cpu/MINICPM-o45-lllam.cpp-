#!/usr/bin/env python3
"""
Fast TTFT + TPOT + max concurrency benchmark.
- 1 repetition (not 3) for speed
- Incremental save after each phase
- Per-process timeout 120s
- Key concurrency levels only
"""
import subprocess, json, time, os, statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL_F16 = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
MODEL_Q8  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
MODEL_Q4  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_0.gguf"
R = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")
R.mkdir(parents=True, exist_ok=True)
OUT = R / "ttft_tpot_full.json"

def run_one(args):
    npu, model, pp, tg = args
    cmd = [f"{BUILD}/llama-bench", "-m", model, "-p", str(pp), "-n", str(tg),
           "-ngl", "99", "-r", "1", "-fa", "1", "-o", "json"]
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(npu)
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "npu": npu}
    if result.returncode != 0:
        return {"error": "OOM" if "failed to load" in (result.stderr or "") else "error", "npu": npu}
    try:
        data = json.loads(result.stdout)
    except:
        return {"error": "json", "npu": npu}
    pp_ts, tg_ts = 0, 0
    for e in data:
        p, g = e.get("n_prompt",0), e.get("n_gen",0)
        ts = e.get("avg_ts",0)
        if p>0 and g==0: pp_ts = ts
        elif p==0 and g>0: tg_ts = ts
    return {
        "npu": npu,
        "pp_tps": pp_ts, "tg_tps": tg_ts,
        "ttft_ms": (pp/pp_ts*1000) if pp_ts>0 else 0,
        "tpot_ms": (1000/tg_ts) if tg_ts>0 else 0,
    }

def bench(npu_ids, n_procs, model, pp=256, tg=256, label=""):
    tasks = [(npu_ids[i % len(npu_ids)], model, pp, tg) for i in range(n_procs)]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=n_procs) as pool:
        for r in pool.map(run_one, tasks):
            results.append(r)
    wall = time.time() - t0
    valid = [r for r in results if "error" not in r]
    n_ok = len(valid)
    if n_ok == 0:
        print(f"  [{label}] {n_procs}procs -> ALL FAILED ({wall:.0f}s)")
        return {"test": label, "nproc": n_procs, "ok": 0, "failed": n_procs, "wall": wall}

    ttfts = [r["ttft_ms"] for r in valid]
    tpots = [r["tpot_ms"] for r in valid]
    agg_tg = sum(r["tg_tps"] for r in valid)
    agg_pp = sum(r["pp_tps"] for r in valid)

    print(f"  [{label}] {n_procs}procs ok={n_ok} TTFT={statistics.mean(ttfts):.0f}ms/{max(ttfts):.0f}ms "
          f"TPOT={statistics.mean(tpots):.1f}ms/{max(tpots):.1f}ms "
          f"AggTG={agg_tg:.0f}tok/s ({wall:.0f}s)")
    return {
        "test": label, "nproc": n_procs, "ok": n_ok, "failed": n_procs - n_ok,
        "ttft_mean": statistics.mean(ttfts), "ttft_max": max(ttfts),
        "tpot_mean": statistics.mean(tpots), "tpot_max": max(tpots),
        "agg_tg": agg_tg, "agg_pp": agg_pp, "wall": wall,
        "per_proc": [{"npu": r["npu"], "ttft": r["ttft_ms"], "tpot": r["tpot_ms"],
                       "tg": r["tg_tps"], "pp": r["pp_tps"]} for r in valid],
    }

def save(all_r):
    with open(OUT, "w") as f:
        json.dump(all_r, f, ensure_ascii=False, indent=2, default=str)

def main():
    print("=" * 80)
    print("  TTFT + TPOT + Max Concurrency Benchmark (F16+FA, pp=256, tg=256)")
    print("=" * 80)
    A = []

    # Baseline
    print("\n  Phase 1: Baseline")
    r = run_one((2, MODEL_F16, 256, 256))
    if "error" not in r:
        print(f"  baseline: TTFT={r['ttft_ms']:.0f}ms TPOT={r['tpot_ms']:.1f}ms TG={r['tg_tps']:.1f} PP={r['pp_tps']:.1f}")
        A.append({"test": "baseline", "nproc": 1, "ok": 1, "failed": 0,
                   "ttft_mean": r["ttft_ms"], "ttft_max": r["ttft_ms"],
                   "tpot_mean": r["tpot_ms"], "tpot_max": r["tpot_ms"],
                   "agg_tg": r["tg_tps"], "agg_pp": r["pp_tps"], "wall": 0})
    save(A)

    # Phase 2: Single card F16
    print("\n  Phase 2: Single card F16 (NPU 2)")
    for n in [2, 4, 8]:
        r = bench([2], n, MODEL_F16, label=f"1card_F16_{n}")
        A.append(r)
        save(A)

    # Phase 3: Dual card F16
    print("\n  Phase 3: Dual card F16 (NPU 2+5)")
    for n in [2, 4, 8, 12]:
        r = bench([2, 5], n, MODEL_F16, label=f"2card_F16_{n}")
        A.append(r)
        save(A)

    # Phase 4: Dual card Q8 (smaller model, more procs)
    print("\n  Phase 4: Dual card Q8_0 (8.2GB)")
    for n in [8, 12, 16]:
        r = bench([2, 5], n, MODEL_Q8, label=f"2card_Q8_{n}")
        A.append(r)
        save(A)

    # Summary
    print("\n" + "=" * 80)
    print("  Summary")
    print("=" * 80)
    base = A[0]["agg_tg"] if A else 1
    print(f"  {'Test':<22} {'P':>3} {'OK':>3} {'TTFT avg':>9} {'TTFT max':>9} {'TPOT avg':>9} {'TPOT max':>9} {'Agg TG':>8} {'x':>6}")
    print(f"  {'-'*22} {'-'*3} {'-'*3} {'-'*9} {'-'*9} {'-'*9} {'-'*9} {'-'*8} {'-'*6}")
    for r in A:
        t = r["test"]; n = r["nproc"]; ok = r["ok"]
        if ok == 0:
            print(f"  {t:<22} {n:>3} {ok:>3}  FAILED")
            continue
        print(f"  {t:<22} {n:>3} {ok:>3} {r['ttft_mean']:>9.0f} {r['ttft_max']:>9.0f} "
              f"{r['tpot_mean']:>9.1f} {r['tpot_max']:>9.1f} {r['agg_tg']:>8.0f} {r['agg_tg']/base:>5.1f}x")
    print(f"\n  Saved: {OUT}")
    print("=" * 80)

if __name__ == "__main__":
    main()
