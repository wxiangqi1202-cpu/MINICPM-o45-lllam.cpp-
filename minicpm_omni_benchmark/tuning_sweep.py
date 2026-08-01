#!/usr/bin/env python3
"""
CANN 推理调优 sweep — 以 baseline (F16+FA+NZ=off, ub=512) 为参照,
逐个开关 CANN 环境变量与 ubatch, 找出更优配置。

在 CANN 9.1 容器内运行, ASCEND_RT_VISIBLE_DEVICES 指定空闲 NPU。
每个配置: llama-bench -p 128 -n 128 -r 3 -fa 1 -ngl 99 -o json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
RESULTS = Path("/workspace/MINICPM-llama/minicpm_omni_benchmark/results")
RESULTS.mkdir(parents=True, exist_ok=True)
OUT = RESULTS / "tuning_sweep.json"

# baseline env (NZ=off 已知最优), 每个配置在此基础上叠加
BASE_ENV = {
    "GGML_CANN_WEIGHT_NZ": "off",
    "LD_LIBRARY_PATH": f"{BUILD}:{os.environ.get('LD_LIBRARY_PATH','')}",
}

# (label, 额外 env, ubatch, 额外 llama-bench 参数)
CONFIGS = [
    ("baseline_ub512",        {},                                              512, []),
    ("prefill_graph",         {"GGML_CANN_PREFILL_USE_GRAPH": "on"},           512, []),
    ("op_fusion",             {"GGML_CANN_OPERATOR_FUSION": "on"},             512, []),
    ("acl_graph_off",         {"GGML_CANN_ACL_GRAPH": "off"},                  512, []),
    ("no_pinned",             {"GGML_CANN_NO_PINNED": "1"},                    512, []),
    ("ub256",                 {},                                              256, []),
    ("ub768",                 {},                                              768, []),
    ("fusion_plus_prefill",   {"GGML_CANN_OPERATOR_FUSION": "on",
                               "GGML_CANN_PREFILL_USE_GRAPH": "on"},           512, []),
]


def run_one(label, extra_env, ub, extra_args, repeats=3):
    env = dict(os.environ)
    env.update(BASE_ENV)
    env.update(extra_env)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL,
           "-p", "128", "-n", "128", "-r", str(repeats),
           "-fa", "1", "-ngl", "99", "-ub", str(ub),
           "-o", "json"] + extra_args
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        return {"label": label, "error": "timeout", "ub": ub, "env": extra_env}
    dt = time.time() - t0
    if r.returncode != 0:
        return {"label": label, "error": r.stderr[:300], "ub": ub, "env": extra_env, "wall": dt}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"label": label, "error": "json", "ub": ub, "env": extra_env,
                "raw": r.stdout[:200], "wall": dt}
    pp_ts = tg_ts = 0
    for e in data:
        p, g = e.get("n_prompt", 0), e.get("n_gen", 0)
        ts = e.get("avg_ts", 0)
        if p > 0 and g == 0:
            pp_ts = ts
        elif p == 0 and g > 0:
            tg_ts = ts
    return {
        "label": label, "ub": ub, "env": extra_env, "wall": round(dt, 1),
        "pp128": round(pp_ts, 1), "tg128": round(tg_ts, 2),
        "tpot_ms": round(1000 / tg_ts, 2) if tg_ts > 0 else 0,
        "ttft_ms": round(128 / pp_ts * 1000, 1) if pp_ts > 0 else 0,
    }


def main():
    print("=" * 78)
    print("  CANN 推理调优 sweep  (baseline: F16 + FA + NZ=off + ub=512)")
    print("=" * 78)
    all_r = []
    base_pp = base_tg = 0
    for label, eenv, ub, extra in CONFIGS:
        print(f"\n  >>> {label}  (ub={ub}, env={eenv})")
        r = run_one(label, eenv, ub, extra)
        all_r.append(r)
        if "error" in r:
            print(f"      ERROR: {r['error']}")
            continue
        if label == "baseline_ub512":
            base_pp, base_tg = r["pp128"], r["tg128"]
        dpp = (r["pp128"] / base_pp - 1) * 100 if base_pp else 0
        dtg = (r["tg128"] / base_tg - 1) * 100 if base_tg else 0
        print(f"      PP128={r['pp128']:.0f} tok/s  TG128={r['tg128']:.1f} tok/s  "
              f"TPOT={r['tpot_ms']:.1f}ms  TTFT={r['ttft_ms']:.1f}ms  ({dtg:+.1f}% TG / {dpp:+.1f}% PP)")
        with open(OUT, "w") as f:
            json.dump(all_r, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"  {'config':<22} {'ub':>4} {'PP128':>8} {'TG128':>8} {'TPOT':>7} {'dTG':>7} {'dPP':>7}")
    print(f"  {'-'*22} {'-'*4} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*7}")
    for r in all_r:
        if "error" in r:
            print(f"  {r['label']:<22} {r.get('ub',''):>4}  ERROR: {r['error'][:40]}")
            continue
        dpp = (r["pp128"] / base_pp - 1) * 100 if base_pp else 0
        dtg = (r["tg128"] / base_tg - 1) * 100 if base_tg else 0
        print(f"  {r['label']:<22} {r['ub']:>4} {r['pp128']:>8.0f} {r['tg128']:>8.1f} "
              f"{r['tpot_ms']:>7.1f} {dtg:>+7.1f} {dpp:>+7.1f}")
    print(f"\n  Saved: {OUT}")
    print("=" * 78)


if __name__ == "__main__":
    main()
