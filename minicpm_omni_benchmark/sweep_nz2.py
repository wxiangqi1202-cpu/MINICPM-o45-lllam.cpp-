#!/usr/bin/env python3
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
F16 = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
Q8  = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"

def run(label, model, env_extra, extra_args=None):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env.update(env_extra)
    cmd = [f"{BUILD}/llama-bench", "-m", model, "-n", "128", "-p", "128",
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

NZ = {"GGML_CANN_WEIGHT_NZ": "off"}

print(f"{'Config':<45} {'tg128':>6}  {'TPOT':>6}  {'pp128':>7}  {'TTFT':>6}")
print(f"{'-'*45} {'-'*6}  {'-'*6}  {'-'*7}  {'-'*6}")

# F16 tests
run("F16 NZ=off (current best)", F16, NZ)
run("F16 NZ=off + ctk=q8_0", F16, NZ, ["-ctk", "q8_0", "-ctv", "q8_0"])
run("F16 NZ=off + ctk=f32", F16, NZ, ["-ctk", "f32", "-ctv", "f32"])
run("F16 NZ=off + log=0", F16, {**NZ, "ASCEND_GLOBAL_LOG_LEVEL": "0"})
run("F16 NZ=off + cache_mode", F16, {**NZ, "ACL_OP_COMPILER_CACHE_MODE": "enable"})

# Q8_0 tests
run("Q8_0 NZ=on (old)", Q8, {})
run("Q8_0 NZ=off", Q8, NZ)
run("Q8_0 NZ=off + ctk=q8_0", Q8, NZ, ["-ctk", "q8_0", "-ctv", "q8_0"])
