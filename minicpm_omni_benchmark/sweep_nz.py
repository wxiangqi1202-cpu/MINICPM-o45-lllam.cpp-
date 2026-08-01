#!/usr/bin/env python3
"""Quick optimization sweep on top of NZ=off baseline."""
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"

def run(label, env_extra, extra_args=None):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env["GGML_CANN_WEIGHT_NZ"] = "off"  # NZ=off is our new baseline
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

print(f"{'Config (all with NZ=off)':<45} {'tg128':>6}  {'TPOT':>6}  {'pp128':>7}  {'TTFT':>6}")
print(f"{'-'*45} {'-'*6}  {'-'*6}  {'-'*7}  {'-'*6}")

run("baseline (NZ=off)", {})
run("+ t=8", {}, ["-t", "8"])
run("+ t=4", {}, ["-t", "4"])
run("+ poll=100", {}, ["--poll", "100"])
run("+ t=8 + poll=100", {}, ["-t", "8", "--poll", "100"])
run("+ sm=none", {}, ["-sm", "none"])
run("+ mmp=0", {}, ["-mmp", "0"])
run("+ b=512", {}, ["-b", "512"])
run("+ b=4096", {}, ["-b", "4096"])
run("+ op_fusion=1", {"ASCEND_OP_FUSION": "1"})
run("+ t=8 + op_fusion=1", {"ASCEND_OP_FUSION": "1"}, ["-t", "8"])
run("+ stream=4", {"ASCEND_PARALLEL_STREAM_NUM": "4"})
run("+ op_fusion + stream=4", {"ASCEND_OP_FUSION": "1", "ASCEND_PARALLEL_STREAM_NUM": "4"})
