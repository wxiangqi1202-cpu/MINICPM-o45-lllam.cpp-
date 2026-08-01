#!/usr/bin/env python3
"""
CANN 调优 round 3 — 补测用户清单里未试的项:
  - KV cache 量化 (--cache-type-k/-v q8_0, q4_0)
  - 线程数 (-t 8 / 32, 默认 192)
  - --mlock
r=5, 含 baseline 与当前最优 (acl_off+prefill+ub256) 同轮对照.
"""
import json, os, subprocess, time
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
RESULTS = Path("/workspace/MINICPM-llama/minicpm_omni_benchmark/results")
OUT = RESULTS / "tuning_sweep_r3.json"
BASE_ENV = {"GGML_CANN_WEIGHT_NZ": "off",
            "LD_LIBRARY_PATH": f"{BUILD}:{os.environ.get('LD_LIBRARY_PATH','')}"}

# (label, 额外 env, ubatch, 额外 llama-bench 参数)
CONFIGS = [
    ("baseline",        {},                                                                     512, []),
    ("best_so_far",     {"GGML_CANN_ACL_GRAPH":"off","GGML_CANN_PREFILL_USE_GRAPH":"on"},       256, []),
    ("kv_q8",           {},                                                                     512, ["--cache-type-k","q8_0","--cache-type-v","q8_0"]),
    ("kv_q4",           {},                                                                     512, ["--cache-type-k","q4_0","--cache-type-v","q4_0"]),
    ("threads_8",       {},                                                                     512, ["-t","8"]),
    ("threads_32",      {},                                                                     512, ["-t","32"]),
    ("mlock",           {},                                                                     512, ["--mlock"]),
    ("best_kv_q8",      {"GGML_CANN_ACL_GRAPH":"off","GGML_CANN_PREFILL_USE_GRAPH":"on"},       256, ["--cache-type-k","q8_0","--cache-type-v","q8_0"]),
]


def run_one(label, eenv, ub, extra, repeats=5):
    env = dict(os.environ); env.update(BASE_ENV); env.update(eenv)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-p", "128", "-n", "128",
           "-r", str(repeats), "-fa", "1", "-ngl", "99", "-ub", str(ub), "-o", "json"] + extra
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=400)
    except subprocess.TimeoutExpired:
        return {"label": label, "error": "timeout"}
    dt = time.time() - t0
    if r.returncode != 0:
        return {"label": label, "error": r.stderr[:300], "wall": round(dt,1)}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"label": label, "error": "json", "raw": r.stdout[:200], "wall": round(dt,1)}
    pp=tg=ppsd=tgsd=tkv=0
    for e in data:
        p,g=e.get("n_prompt",0),e.get("n_gen",0)
        if p>0 and g==0: pp=e.get("avg_ts",0); ppsd=e.get("stddev_ts",0)
        elif p==0 and g>0: tg=e.get("avg_ts",0); tgsd=e.get("stddev_ts",0)
        tkv = e.get("type_k","")
    return {"label": label, "ub": ub, "args": extra, "type_k": tkv, "wall": round(dt,1),
            "pp128": round(pp,1), "pp_std": round(ppsd,1),
            "tg128": round(tg,2), "tg_std": round(tgsd,2),
            "tpot_ms": round(1000/tg,2) if tg else 0,
            "ttft_ms": round(128/pp*1000,1) if pp else 0}


def main():
    print("="*84); print("  CANN 调优 round 3  (r=5: KV量化 / 线程 / mlock)"); print("="*84)
    allr=[]; bp=bt=0
    for label,eenv,ub,extra in CONFIGS:
        print(f"\n  >>> {label} (ub={ub}, env={eenv}, args={extra})")
        r=run_one(label,eenv,ub,extra); allr.append(r)
        if "error" in r:
            print(f"      ERROR: {r['error']}"); continue
        if label=="baseline": bp,bt=r["pp128"],r["tg128"]
        dpp=(r["pp128"]/bp-1)*100 if bp else 0; dtg=(r["tg128"]/bt-1)*100 if bt else 0
        print(f"      PP128={r['pp128']:.0f}±{r['pp_std']:.0f}  TG128={r['tg128']:.1f}±{r['tg_std']:.1f}  "
              f"TPOT={r['tpot_ms']:.1f}ms  kv={r.get('type_k','')}  ({dtg:+.1f}% TG / {dpp:+.1f}% PP)")
        with open(OUT,"w") as f: json.dump(allr,f,ensure_ascii=False,indent=2)
    print("\n"+"="*84)
    print(f"  {'config':<14} {'ub':>4} {'kv':>5} {'PP128':>9} {'TG128':>9} {'TPOT':>6} {'dTG':>7} {'dPP':>7}")
    print(f"  {'-'*14} {'-'*4} {'-'*5} {'-'*9} {'-'*9} {'-'*6} {'-'*7} {'-'*7}")
    for r in allr:
        if "error" in r:
            print(f"  {r['label']:<14}  ERROR: {r['error'][:40]}"); continue
        dpp=(r["pp128"]/bp-1)*100 if bp else 0; dtg=(r["tg128"]/bt-1)*100 if bt else 0
        print(f"  {r['label']:<14} {r['ub']:>4} {r.get('type_k',''):>5} "
              f"{r['pp128']:>5.0f}±{r['pp_std']:<3.0f} {r['tg128']:>5.1f}±{r['tg_std']:<3.1f} "
              f"{r['tpot_ms']:>6.1f} {dtg:>+7.1f} {dpp:>+7.1f}")
    print(f"\n  Saved: {OUT}"); print("="*84)

if __name__=="__main__":
    main()
