#!/usr/bin/env python3
"""TTFT + TPOT + max concurrency. With warmup, 180s timeout."""
import subprocess, json, time, os, statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
F16 = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
Q8  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
R = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")
OUT = R / "ttft_max_final.json"

def run_one(args):
    npu, model, label = args
    cmd = [f"{BUILD}/llama-bench", "-m", model, "-p", "256", "-n", "128",
           "-ngl", "99", "-r", "1", "-fa", "1", "-o", "json"]
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(npu)
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "npu": npu, "label": label}
    if r.returncode != 0:
        return {"error": "OOM" if "failed to load" in (r.stderr or "") else "err", "npu": npu, "label": label}
    try:
        data = json.loads(r.stdout)
    except:
        return {"error": "json", "npu": npu, "label": label}
    pp_ts = tg_ts = 0
    for e in data:
        p, g = e.get("n_prompt",0), e.get("n_gen",0)
        ts = e.get("avg_ts",0)
        if p>0 and g==0: pp_ts = ts
        elif p==0 and g>0: tg_ts = ts
    return {"npu": npu, "label": label, "pp_tps": pp_ts, "tg_tps": tg_ts,
            "ttft_ms": (256/pp_ts*1000) if pp_ts>0 else 0,
            "tpot_ms": (1000/tg_ts) if tg_ts>0 else 0}

def bench(npus, n, model, label):
    tasks = [(npus[i%len(npus)], model, label) for i in range(n)]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=n) as pool:
        futs = {pool.submit(run_one, t): i for i, t in enumerate(tasks)}
        for f in as_completed(futs):
            results.append(f.result())
            ok = len([r for r in results if "error" not in r])
            print(f"    {label}: {ok}/{len(results)} done...", flush=True)
    wall = time.time() - t0
    ok = [r for r in results if "error" not in r]
    if not ok:
        print(f"  {label}: {n}p -> ALL FAILED ({wall:.0f}s)")
        return {"test": label, "n": n, "ok": 0, "wall": wall}
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    agg = sum(r["tg_tps"] for r in ok)
    print(f"  {label}: {n}p ok={len(ok)} TTFT={statistics.mean(ttfts):.0f}/{max(ttfts):.0f}ms "
          f"TPOT={statistics.mean(tpots):.1f}/{max(tpots):.1f}ms TG={agg:.0f}tok/s ({wall:.0f}s)")
    return {"test": label, "n": n, "ok": len(ok), "fail": n-len(ok),
            "ttft_mean": statistics.mean(ttfts), "ttft_max": max(ttfts),
            "tpot_mean": statistics.mean(tpots), "tpot_max": max(tpots),
            "agg_tg": agg, "wall": wall}

def main():
    print("=" * 80)
    print("  TTFT + TPOT + Max Concurrency (F16+FA, pp=256, tg=128, with warmup)")
    print("=" * 80)
    A = []

    print("\n  Phase 1: Baseline (NPU 2)")
    r = run_one((2, F16, "base"))
    if "error" not in r:
        print(f"  base: TTFT={r['ttft_ms']:.1f}ms TPOT={r['tpot_ms']:.1f}ms TG={r['tg_tps']:.1f}")
        A.append({"test":"base","n":1,"ok":1,"fail":0,"ttft_mean":r["ttft_ms"],"ttft_max":r["ttft_ms"],
                   "tpot_mean":r["tpot_ms"],"tpot_max":r["tpot_ms"],"agg_tg":r["tg_tps"],"wall":0})

    print("\n  Phase 2: Single card F16 (NPU 2)")
    for n in [2, 4]:
        A.append(bench([2], n, F16, f"1F16_{n}"))

    print("\n  Phase 3: Dual card F16 (NPU 2+5)")
    for n in [2, 4, 8]:
        A.append(bench([2,5], n, F16, f"2F16_{n}"))

    print("\n  Phase 4: Dual card Q8 (NPU 2+5)")
    for n in [8, 12, 16]:
        A.append(bench([2,5], n, Q8, f"2Q8_{n}"))

    base = A[0].get("agg_tg",1) if A else 1
    print("\n" + "=" * 80)
    print(f"  {'Test':<12} {'P':>3} {'OK':>3} {'TTFT avg':>8} {'TTFT max':>8} {'TPOT avg':>8} {'TPOT max':>8} {'Agg TG':>8} {'x':>5}")
    print(f"  {'-'*12} {'-'*3} {'-'*3} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*5}")
    for r in A:
        if r["ok"] == 0:
            print(f"  {r['test']:<12} {r['n']:>3} {0:>3}  FAILED")
            continue
        print(f"  {r['test']:<12} {r['n']:>3} {r['ok']:>3} {r['ttft_mean']:>8.1f} {r['ttft_max']:>8.1f} "
              f"{r['tpot_mean']:>8.1f} {r['tpot_max']:>8.1f} {r['agg_tg']:>8.0f} {r['agg_tg']/base:>4.1f}x")
    with open(OUT, "w") as f:
        json.dump(A, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Saved: {OUT}")
    print("=" * 80)

if __name__ == "__main__":
    main()
