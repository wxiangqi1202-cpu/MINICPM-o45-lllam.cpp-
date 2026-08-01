#!/usr/bin/env python3
import subprocess, json, os, sys

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
MODEL = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
env["ASCEND_RT_VISIBLE_DEVICES"] = "2"

tests = [
    ("baseline t=192 poll=50",  ["-t", "192", "--poll", "50"]),
    ("t=8 poll=100",            ["-t", "8",  "--poll", "100"]),
    ("t=16 poll=100",           ["-t", "16", "--poll", "100"]),
    ("t=8 poll=90",             ["-t", "8",  "--poll", "90"]),
    ("t=8 poll=100 mmp=0",      ["-t", "8",  "--poll", "100", "-mmp", "0"]),
    ("t=8 poll=100 b=512",      ["-t", "8",  "--poll", "100", "-b", "512"]),
    ("t=8 poll=100 no-warmup",  ["-t", "8",  "--poll", "100", "--no-warmup"]),
]

print(f"{'Config':<30} {'tok/s':>8} {'TPOT(ms)':>9}")
print(f"{'-'*30} {'-'*8} {'-'*9}")

for name, extra_args in tests:
    cmd = [f"{BUILD}/llama-bench", "-m", MODEL, "-n", "128", "-p", "0",
           "-ngl", "99", "-r", "3", "-fa", "1", "-o", "json"] + extra_args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        data = json.loads(r.stdout)
        ts = data[0]["avg_ts"]
        print(f"{name:<30} {ts:>8.1f} {1000/ts:>9.1f}")
    except Exception as e:
        print(f"{name:<30} ERROR: {e}")
