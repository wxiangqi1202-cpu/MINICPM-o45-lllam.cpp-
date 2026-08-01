#!/usr/bin/env python3
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"

def run(label, env_extra, extra_args=None):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env["GGML_CANN_WEIGHT_NZ"] = "off"
    env.update(env_extra)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-n", "128", "-p", "128",
           "-ngl", "99", "-r", "3", "-fa", "1", "-o", "json"]
    if extra_args:
        cmd += extra_args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
        if r.returncode != 0:
            print(f"{label:<45} ERROR")
            return
        data = json.loads(r.stdout)
        pp_ts = tg_ts = 0
        for e in data:
            p, g = e.get("n_prompt",0), e.get("n_gen",0)
            ts = e.get("avg_ts",0)
            if p>0 and g==0: pp_ts = ts
            elif p==0 and g>0: tg_ts = ts
        ttft = 128/pp_ts*1000 if pp_ts>0 else 0
        tpot = 1000/tg_ts if tg_ts>0 else 0
        print(f"{label:<45} TG={tg_ts:>6.1f}  TPOT={tpot:>5.1f}ms  PP={pp_ts:>7.1f}  TTFT={ttft:>5.1f}ms")
    except Exception as e:
        print(f"{label:<45} ERROR: {str(e)[:30]}")

print(f"{'Config':<45} {'tg128':>6}  {'TPOT':>6}  {'pp128':>7}  {'TTFT':>6}")
print(f"{'-'*45} {'-'*6}  {'-'*6}  {'-'*7}  {'-'*6}")

NZ = {"GGML_CANN_WEIGHT_NZ": "off"}

run("baseline (NZ=off)", {})
run("MEM_POOL=1", {"GGML_CANN_MEM_POOL": "1"})
run("NO_PINNED", {"GGML_CANN_NO_PINNED": "1"})
run("DISABLE_BUF_POOL_CLEAN", {"GGML_CANN_DISABLE_BUF_POOL_CLEAN": "on"})
run("ctk=bf16 ctv=bf16", {}, ["-ctk", "bf16", "-ctv", "bf16"])
run("ctk=bf16 only", {}, ["-ctk", "bf16"])
run("ctv=bf16 only", {}, ["-ctv", "bf16"])
run("no-host=1", {}, ["--no-host", "1"])
run("MEM_POOL + NO_PINNED", {"GGML_CANN_MEM_POOL": "1", "GGML_CANN_NO_PINNED": "1"})
run("all env vars combined", {"GGML_CANN_MEM_POOL": "1", "GGML_CANN_NO_PINNED": "1", "GGML_CANN_DISABLE_BUF_POOL_CLEAN": "on"})
