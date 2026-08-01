#!/usr/bin/env python3
"""Test CANN env vars and weight format options."""
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"

def run(label, env_extra):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env.update(env_extra)
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-n", "128", "-p", "0",
           "-ngl", "99", "-r", "3", "-fa", "1", "-o", "json"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        data = json.loads(r.stdout)
        ts = data[0]["avg_ts"]
        print(f"{label:<40} {ts:>7.1f} tok/s  TPOT={1000/ts:.1f}ms")
    except:
        print(f"{label:<40} ERROR")

print(f"{'Config':<40} {'tg128':>7}  {'TPOT':>8}")
print(f"{'-'*40} {'-'*7}  {'-'*8}")

run("baseline", {})
run("GGML_CANN_WEIGHT_NZ=off", {"GGML_CANN_WEIGHT_NZ": "off"})
run("ASCEND_OP_FUSION=1", {"ASCEND_OP_FUSION": "1"})
run("ASCEND_PARALLEL_STREAM_NUM=4", {"ASCEND_PARALLEL_STREAM_NUM": "4"})
run("ASCEND_PARALLEL_STREAM_NUM=8", {"ASCEND_PARALLEL_STREAM_NUM": "8"})
run("ACL_OP_SELECT_IMPL_MODE=high", {"ACL_OP_SELECT_IMPL_MODE": "high_performance"})
run("op_fusion + parallel_stream=4", {"ASCEND_OP_FUSION": "1", "ASCEND_PARALLEL_STREAM_NUM": "4"})
run("NZ=off + op_fusion", {"GGML_CANN_WEIGHT_NZ": "off", "ASCEND_OP_FUSION": "1"})
