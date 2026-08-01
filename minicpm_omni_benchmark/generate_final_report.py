#!/usr/bin/env python3
"""
Final comprehensive benchmark report with all optimizations.
Parses llama-bench JSON + omni-cli logs for TTFT/TPOT.
"""
import json, re, statistics
from pathlib import Path

R = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")

def load_bench(fname):
    f = R / fname
    if not f.exists(): return {}, {}
    with open(f) as fh:
        data = json.load(fh)
    pp, tg = {}, {}
    for e in data:
        p, g = e.get("n_prompt",0), e.get("n_gen",0)
        ts = e.get("avg_ts", 0)
        if p > 0 and g == 0: pp[p] = ts
        elif p == 0 and g > 0: tg[g] = ts
    return pp, tg

def parse_omni(fname):
    f = R / fname
    if not f.exists(): return {}
    text = f.read_text()
    prefills = re.findall(r"prefill \d+ .*?: ([\d.]+) s", text)
    vision_ms = re.findall(r"image encoded in\s+([\d.]+) ms", text)
    decode_starts = re.findall(r"stream_decode.*?n_past=(\d+)", text)
    llm_starts = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+) LLM decode:", text)
    decode_ends_npast = re.findall(r"Decode .*?n_past=(\d+)", text)
    decode_ends_time = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+).*?detected end token", text)
    kv_overflows = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+).*?KV Cache.*?n_past=(\d+)", text)

    def t2s(t):
        parts = t.split(":")
        return int(parts[0])*3600 + int(parts[1])*60 + float(parts[2])

    result = {
        "prefills_s": [float(x) for x in prefills],
        "vision_ms": [float(x) for x in vision_ms],
    }
    n_past_start = int(decode_starts[0]) if decode_starts else 0
    if llm_starts:
        start_t = t2s(llm_starts[0])
        if decode_ends_time:
            # End token detected - use actual n_past from "Decode 结束" line
            end_t = t2s(decode_ends_time[0])
            n_past_end = int(decode_ends_npast[0]) if decode_ends_npast else 4095
            tokens = n_past_end - n_past_start
            dur = end_t - start_t
            if tokens > 0 and dur > 0:
                result["decode_tokens"] = tokens
                result["decode_tps"] = tokens / dur
                result["tpot_ms"] = 1000 / (tokens / dur)
        elif kv_overflows:
            # KV cache overflow - model generated up to context limit
            end_t = t2s(kv_overflows[0][0])
            n_past_end = int(kv_overflows[0][1])
            tokens = n_past_end - n_past_start
            dur = end_t - start_t
            if tokens > 0 and dur > 0:
                result["decode_tokens"] = tokens
                result["decode_tps"] = tokens / dur
                result["tpot_ms"] = 1000 / (tokens / dur)
    if decode_starts and llm_starts:
        # Find the stream_decode timestamp from the full text
        sd_times = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+).*?stream_decode", text)
        if sd_times:
            result["ttft_ms"] = (t2s(llm_starts[0]) - t2s(sd_times[0])) * 1000
    if prefills:
        result["system_prefill_s"] = float(prefills[0])
        if len(prefills) > 1:
            rounds = [float(x) for x in prefills[1:]]
            result["avg_round_prefill_s"] = sum(rounds) / len(rounds)
    return result

configs_llm = {
    "Q4_0 无FA":      "llama_bench_cann_npu.json",
    "Q4_0 +FA":       "llama_bench_q4_0_fa.json",
    "Q8_0 +FA":       "llama_bench_q8_0_fa.json",
    "F16 无FA":       "llama_bench_f16_nofa.json",
    "F16 +FA":        "llama_bench_f16_fa.json",
    "F16 +FA +ub1024":"llama_bench_f16_fa_ub1024.json",
}

all_pp, all_tg = {}, {}
for name, fname in configs_llm.items():
    pp, tg = load_bench(fname)
    all_pp[name] = pp
    all_tg[name] = tg

omni_q4 = parse_omni("llama_omni_multimodal_npu.log")
omni_f16 = parse_omni("llama_omni_f16_multimodal.log")

print("=" * 84)
print("  llama.cpp-omni 完整 Benchmark 报告 — MiniCPM-o 4.5 on Ascend 910B2")
print("=" * 84)
print("  硬件: Ascend 910B2 (64GB HBM) | CANN 9.1 | NPU 2")
print("  模型: Q4_0 (4.5GB) / Q8_0 (8.2GB) / F16 (16GB)")
print("  优化: Flash Attention / ubatch / KV cache")
print()

print("-" * 84)
print("  一、LLM llama-bench — TPOT (ms/token, 越低越好)")
print("-" * 84)
print(f"  {'配置':<22} {'tg128':>8} {'tg256':>8} {'tg512':>8} {'均值':>8}")
print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for name in configs_llm:
    tg = all_tg.get(name, {})
    vals = []
    for k in [128, 256, 512]:
        if k in tg and tg[k] > 0: vals.append(f"{1000/tg[k]:.1f}")
        else: vals.append("—")
    nums = [1000/tg[k] for k in [128,256,512] if k in tg and tg[k] > 0]
    avg = f"{statistics.mean(nums):.1f}" if nums else "—"
    print(f"  {name:<22} {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {avg:>8}")
print()

print("-" * 84)
print("  二、LLM 生成吞吐 (tok/s, 越高越好)")
print("-" * 84)
print(f"  {'配置':<22} {'tg128':>8} {'tg256':>8} {'tg512':>8} {'均值':>8}")
print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for name in configs_llm:
    tg = all_tg.get(name, {})
    vals = []
    for k in [128, 256, 512]:
        if k in tg: vals.append(f"{tg[k]:.1f}")
        else: vals.append("—")
    nums = [tg[k] for k in [128,256,512] if k in tg]
    avg = f"{statistics.mean(nums):.1f}" if nums else "—"
    print(f"  {name:<22} {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {avg:>8}")
print()

print("-" * 84)
print("  三、LLM Prompt 处理吞吐 (tok/s, 越高越好)")
print("-" * 84)
print(f"  {'配置':<22} {'pp128':>8} {'pp256':>8} {'pp512':>8}")
print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")
for name in configs_llm:
    pp = all_pp.get(name, {})
    vals = []
    for k in [128, 256, 512]:
        if k in pp: vals.append(f"{pp[k]:.1f}")
        else: vals.append("—")
    print(f"  {name:<22} {vals[0]:>8} {vals[1]:>8} {vals[2]:>8}")
print()

print("-" * 84)
print("  四、多模态推理 (音频+视觉, --no-tts, 5轮, NPU)")
print("-" * 84)
print(f"  {'指标':<28} {'Q4_0':>14} {'F16':>14}")
print(f"  {'-'*28} {'-'*14} {'-'*14}")

def gv(d, key, fmt, unit=""):
    v = d.get(key)
    return f"{v:{fmt}}{unit}" if v else "—"

for label, key, fmt, unit in [
    ("系统 prompt prefill",   "system_prefill_s",    ".3f", "s"),
    ("平均每轮 prefill",      "avg_round_prefill_s", ".3f", "s"),
    ("TTFT",                  "ttft_ms",             ".1f", "ms"),
    ("Decode 吞吐",           "decode_tps",          ".1f", " tok/s"),
    ("TPOT",                  "tpot_ms",             ".1f", "ms"),
    ("Decode token 数",       "decode_tokens",       ".0f", ""),
]:
    s1 = gv(omni_q4, key, fmt, unit)
    s2 = gv(omni_f16, key, fmt, unit)
    print(f"  {label:<28} {s1:>14} {s2:>14}")

v1 = statistics.mean(omni_q4.get("vision_ms",[0])) if omni_q4.get("vision_ms") else 0
v2 = statistics.mean(omni_f16.get("vision_ms",[0])) if omni_f16.get("vision_ms") else 0
print(f"  {'视觉编码 (均值)':<28} {v1:>13.1f}ms {v2:>13.1f}ms")
print()

print("-" * 84)
print("  五、相对提升汇总 (以 Q4_0 无FA 为基线)")
print("-" * 84)
base_tg = all_tg.get("Q4_0 无FA", {})
base_tpot = 1000/base_tg[128] if 128 in base_tg else 0
print(f"  {'配置':<22} {'tg128提速':>10} {'TPOT改善':>10} {'TPOT(ms)':>10}")
print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10}")
print(f"  {'Q4_0 无FA (基线)':<22} {'1.0x':>10} {'—':>10} {base_tpot:>10.1f}")
for name in configs_llm:
    if name == "Q4_0 无FA": continue
    tg = all_tg.get(name, {})
    if 128 in tg and 128 in base_tg:
        speedup = tg[128] / base_tg[128]
        tpot = 1000 / tg[128]
        improvement = (1 - tpot/base_tpot) * 100
        print(f"  {name:<22} {speedup:>9.1f}x {improvement:>9.1f}% {tpot:>10.1f}")
print()

print("-" * 84)
print("  六、vs vLLM-Ascend (README.md 最优配置)")
print("-" * 84)
print(f"  {'方案':<28} {'TPOT(ms)':>10} {'单流(tok/s)':>12} {'满载(tok/s)':>12}")
print(f"  {'-'*28} {'-'*10} {'-'*12} {'-'*12}")
print(f"  {'vLLM W8A8 (5req/s)':<28} {'13.6':>10} {'447':>12} {'813':>12}")
print(f"  {'vLLM W8A8 (50并发)':<28} {'20.1':>10} {'—':>12} {'2,347':>12}")
print(f"  {'vLLM W8A8 (100并发)':<28} {'27.5':>10} {'—':>12} {'3,077':>12}")
best = "F16 +FA"
if best in all_tg and 128 in all_tg[best]:
    tpot = 1000/all_tg[best][128]
    print(f"  {'llama.cpp F16+FA (最优)':<28} {tpot:>10.1f} {all_tg[best][128]:>12.1f} {'N/A':>12}")
q8 = "Q8_0 +FA"
if q8 in all_tg and 128 in all_tg[q8]:
    tpot = 1000/all_tg[q8][128]
    print(f"  {'llama.cpp Q8_0+FA':<28} {tpot:>10.1f} {all_tg[q8][128]:>12.1f} {'N/A':>12}")
print()

print("-" * 84)
print("  七、失败/无效的优化尝试")
print("-" * 84)
print("""
  x KV cache Q8_0 (-ctk q8_0 -ctv q8_0): CANN 后端崩溃 (core dump)
  x ACL Graph 模式 (-DUSE_ACL_GRAPH=ON): 与 FA 持平, 无额外收益
  ~ ubatch 1024 (-ub 1024): tg +1.7%, pp +1%, 边际收益可忽略
  x Speculative decoding: 需要 smaller draft 模型, 当前无可用的 draft
  x W8A8 复用: 格式不兼容, 转换会丢失 INT8 量化信息
""")
print("=" * 84)
