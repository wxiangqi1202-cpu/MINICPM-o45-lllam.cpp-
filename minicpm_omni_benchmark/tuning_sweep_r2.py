#!/usr/bin/env python3
"""
CANN 调优 round 2 — r=5 降低噪声, 同轮含 baseline 做公平对照.
堆叠第一轮正向旋钮 (acl_graph_off + prefill_graph + ub256),
并测 op_fusion 配合 acl_off 能否恢复 PP.
"""
import json, os, subprocess, time
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
RESULTS = Path("/workspace/MINICPM-llama/minicpm_omni_benchmark/results")
OUT = RESULTS / "tuning_sweep_r2.json"
BASE_ENV = {"GGML_CANN_WEIGHT_NZ": "off",
            "LD_LIBRARY_PATH": f"{BUILD}:{os.environ.get('LD_LIBRARY_PATH','')}"}

CONFIGS = [
    ("baseline",            {},                                                                   512),
    ("acl_off",             {"GGML_CANN_ACL_GRAPH": "off"},                                       512),
    ("acl_off_prefill",     {"GGML_CANN_ACL_GRAPH": "off", "GGML_CANN_PREFILL_USE_GRAPH": "on"},  512),
    ("acl_off_ub256",       {"GGML_CANN_ACL_GRAPH": "off"},                                       256),
    ("acl_off_prefill_ub256",{"GGML_CANN_ACL_GRAPH":"off","GGML_CANN_PREFILL_USE_GRAPH":"on"},   256),
    ("acl_off_fusion",      {"GGML_CANN_ACL_GRAPH": "off", "GGML_CANN_OPERATOR_FUSION": "on"},    512),
    ("kitchen_sink",        {"GGML_CANN_ACL_GRAPH":"off","GGML_CANN_PREFILL_USE_GRAPH":"on",
                             "GGML_CANN_OPERATOR_FUSION":"on"},                                   256),
]


def run_one(label, eenv, ub, repeats=5):
    env = dict(os.environ); env.update(BASE_ENV); env.update(eenv)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-p", "128", "-n", "128",
           "-r", str(repeats), "-fa", "1", "-ngl", "99", "-ub", str(ub), "-o", "json"]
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
    pp = tg = ppsd = tgsd = 0
    for e in data:
        p, g = e.get("n_prompt",0), e.get("n_gen",0)
        if p>0 and g==0:
            pp = e.get("avg_ts",0); ppsd = e.get("stddev_ts",0)
        elif p==0 and g>0:
            tg = e.get("avg_ts",0); tgsd = e.get("stddev_ts",0)
    return {"label": label, "ub": ub, "env": eenv, "wall": round(dt,1),
            "pp128": round(pp,1), "pp_std": round(ppsd,1),
            "tg128": round(tg,2), "tg_std": round(tgsd,2),
            "tpot_ms": round(1000/tg,2) if tg else 0,
            "ttft_ms": round(128/pp*1000,1) if pp else 0}


def main():
    print("="*82); print("  CANN 调优 round 2  (r=5, baseline=F16+FA+NZ=off+ub512)"); print("="*82)
    allr=[]; bp=bt=0
    for label,eenv,ub in CONFIGS:
        print(f"\n  >>> {label} (ub={ub}, env={eenv})")
        r=run_one(label,eenv,ub); allr.append(r)
        if "error" in r:
            print(f"      ERROR: {r['error']}"); continue
        if label=="baseline": bp,bt=r["pp128"],r["tg128"]
        dpp=(r["pp128"]/bp-1)*100 if bp else 0; dtg=(r["tg128"]/bt-1)*100 if bt else 0
        print(f"      PP128={r['pp128']:.0f}±{r['pp_std']:.0f}  TG128={r['tg128']:.1f}±{r['tg_std']:.1f}  "
              f"TPOT={r['tpot_ms']:.1f}ms  ({dtg:+.1f}% TG / {dpp:+.1f}% PP)")
        with open(OUT,"w") as f: json.dump(allr,f,ensure_ascii=False,indent=2)
    print("\n"+"="*82)
    print(f"  {'config':<22} {'ub':>4} {'PP128':>9} {'TG128':>9} {'TPOT':>6} {'dTG':>7} {'dPP':>7}")
    print(f"  {'-'*22} {'-'*4} {'-'*9} {'-'*9} {'-'*6} {'-'*7} {'-'*7}")
    for r in allr:
        if "error" in r:
            print(f"  {r['label']:<22} {'':>4}  ERROR: {r['error'][:40]}"); continue
        dpp=(r["pp128"]/bp-1)*100 if bp else 0; dtg=(r["tg128"]/bt-1)*100 if bt else 0
        print(f"  {r['label']:<22} {r['ub']:>4} {r['pp128']:>5.0f}±{r['pp_std']:<3.0f} "
              f"{r['tg128']:>5.1f}±{r['tg_std']:<3.1f} {r['tpot_ms']:>6.1f} {dtg:>+7.1f} {dpp:>+7.1f}")
    print(f"\n  Saved: {OUT}"); print("="*82)

if __name__=="__main__":
    main()
