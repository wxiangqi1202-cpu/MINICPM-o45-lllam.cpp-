#!/usr/bin/env python3
import subprocess, json, os

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
env["ASCEND_RT_VISIBLE_DEVICES"] = "2"

tests = [
    ("baseline",                   []),
    ("MLP on CPU",                 ["-ot", ".*mlp.*=CPU"]),
    ("attn on CPU",                ["-ot", ".*self_attn.*=CPU"]),
    ("MLP+attn on CPU (all blk)",  ["-ot", ".*blk.*=CPU"]),
    ("sm=none",                    ["-sm", "none"]),
    ("c=2048",                     ["-c", "2048"]),
    ("c=4096",                     ["-c", "4096"]),
    ("no-op-offload=1",            ["-no-op-offload", "1"]),
    ("MLP CPU t=64",               ["-ot", ".*mlp.*=CPU", "-t", "64"]),
    ("MLP CPU t=128",              ["-ot", ".*mlp.*=CPU", "-t", "128"]),
]

print(f"{'Config':<35} {'tok/s':>8} {'TPOT(ms)':>9}")
print(f"{'-'*35} {'-'*8} {'-'*9}")

for name, extra_args in tests:
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-n", "128", "-p", "0",
           "-ngl", "99", "-r", "2", "-fa", "1", "-o", "json"] + extra_args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        if r.returncode != 0:
            print(f"{name:<35} ERROR")
            continue
        data = json.loads(r.stdout)
        ts = data[0]["avg_ts"]
        print(f"{name:<35} {ts:>8.1f} {1000/ts:>9.1f}")
    except Exception as e:
        print(f"{name:<35} ERROR: {str(e)[:30]}")
