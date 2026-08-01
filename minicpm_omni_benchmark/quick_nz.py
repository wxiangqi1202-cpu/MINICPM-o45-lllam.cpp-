#!/usr/bin/env python3
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"

def run(label, env_extra, extra_args=None):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env.update(env_extra)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-n", "128", "-p", "0",
           "-ngl", "99", "-r", "5", "-fa", "1", "-o", "json"]
    if extra_args:
        cmd += extra_args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        data = json.loads(r.stdout)
        ts = data[0]["avg_ts"]
        print(f"{label:<45} {ts:>7.1f} tok/s  TPOT={1000/ts:.1f}ms")
        return ts
    except:
        print(f"{label:<45} ERROR")
        return 0

print(f"{'Config':<45} {'tg128':>7}  {'TPOT':>8}")
print(f"{'-'*45} {'-'*7}  {'-'*8}")

NZ_OFF = {"GGML_CANN_WEIGHT_NZ": "off"}

run("baseline (NZ=on)", {})
run("NZ=off", NZ_OFF)
run("NZ=off + op_fusion", {**NZ_OFF, "ASCEND_OP_FUSION": "1"})
run("NZ=off + t=8", NZ_OFF, ["-t", "8"])
run("NZ=off + t=4", NZ_OFF, ["-t", "4"])
run("NZ=off + poll=100", NZ_OFF, ["--poll", "100"])
run("NZ=off + t=8 + poll=100", NZ_OFF, ["-t", "8", "--poll", "100"])
run("NZ=off + op_fusion + t=8", {**NZ_OFF, "ASCEND_OP_FUSION": "1"}, ["-t", "8"])
run("NZ=off + op_fusion + t=8 + poll=100", {**NZ_OFF, "ASCEND_OP_FUSION": "1"}, ["-t", "8", "--poll", "100"])
run("NZ=off + stream=4", {**NZ_OFF, "ASCEND_PARALLEL_STREAM_NUM": "4"})
run("NZ=off + op_fusion + stream=4", {**NZ_OFF, "ASCEND_OP_FUSION": "1", "ASCEND_PARALLEL_STREAM_NUM": "4"})
