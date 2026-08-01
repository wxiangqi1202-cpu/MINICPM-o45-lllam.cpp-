#!/usr/bin/env python3
"""
llama.cpp-omni Benchmark Report Generator
Parses llama-bench JSON + omni-cli logs to produce a unified report.
"""
import json, re, os, glob
from pathlib import Path

RESULTS_DIR = Path("/mnt/nvme1/wxq/minicpm_omni_benchmark/results")

def parse_llama_bench(filepath):
    with open(filepath) as f:
        data = json.load(f)
    results = {"pp": {}, "tg": {}, "pg": {}}
    for e in data:
        pp = e.get("n_prompt", 0)
        tg = e.get("n_gen", 0)
        ts = e.get("avg_ts", 0)
        if pp > 0 and tg == 0:
            results["pp"][pp] = ts
        elif pp == 0 and tg > 0:
            results["tg"][tg] = ts
        elif pp > 0 and tg > 0:
            results["pg"][f"{pp}+{tg}"] = ts
    return results

def parse_omni_log(filepath):
    with open(filepath) as f:
        text = f.read()
    prefills = re.findall(r"prefill \d+ .*?: ([\d.]+) s", text)
    vision_times = re.findall(r"image encoded in\s+([\d.]+) ms", text)
    overview_times = re.findall(r"overview encoded in\s+([\d.]+) ms", text)
    decode_starts = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+) 📍 stream_decode", text)
    llm_starts = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+) LLM decode:", text)
    decode_ends = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d+) 📍 Decode 结束: n_past=(\d+)", text)
    n_past_starts = re.findall(r"📍 stream_decode 开始: n_past=(\d+)", text)
    return {
        "prefills_s": [float(x) for x in prefills],
        "vision_encode_ms": [float(x) for x in vision_times],
        "overview_encode_ms": [float(x) for x in overview_times],
        "n_rounds": len(prefills),
    }

def time_to_sec(t):
    parts = t.split(":")
    return int(parts[0])*3600 + int(parts[1])*60 + float(parts[2])

def main():
    print("=" * 72)
    print("  llama.cpp-omni Benchmark Report — MiniCPM-o 4.5 on Ascend 910B2")
    print("=" * 72)
    print("  Date: 2026-07-19")
    print("  Hardware: Ascend 910B2 (64GB HBM), 192 CPU threads (aarch64)")
    print("  CANN: 9.1.0-beta.1 (Docker: cann:9.1.0-beta.1)")
    print("  Model: MiniCPM-o-4_5 Q4_0 (4.5GB LLM + 1.0GB Vision + 0.6GB Audio)")
    print("  Backend: CANN (NPU) / CPU-only")
    print()

    # ── llama-bench NPU ──
    npu_file = RESULTS_DIR / "llama_bench_cann_npu.json"
    if npu_file.exists():
        npu = parse_llama_bench(npu_file)
        print("─" * 72)
        print("  llama-bench — CANN/NPU (Q4_0, -ngl 99)")
        print("─" * 72)
        print(f"  {'Test':<20} {'tok/s':>10} {'TPOT(ms)':>10}")
        print(f"  {'─'*20} {'─'*10} {'─'*10}")
        for k, v in sorted(npu["pp"].items()):
            print(f"  pp{str(k):<17} {v:>10.1f} {'—':>10}")
        for k, v in sorted(npu["tg"].items()):
            print(f"  tg{str(k):<17} {v:>10.1f} {1000/v:>10.1f}")
        for k, v in sorted(npu["pg"].items()):
            print(f"  pg{str(k):<17} {v:>10.1f} {'—':>10}")
        print()

    # ── llama-bench CPU ──
    cpu_file = RESULTS_DIR / "llama_bench_cpu.json"
    if cpu_file.exists():
        cpu = parse_llama_bench(cpu_file)
        print("─" * 72)
        print("  llama-bench — CPU only (Q4_0, -ngl 0, 64 threads)")
        print("─" * 72)
        print(f"  {'Test':<20} {'tok/s':>10} {'TPOT(ms)':>10}")
        print(f"  {'─'*20} {'─'*10} {'─'*10}")
        for k, v in sorted(cpu["pp"].items()):
            print(f"  pp{str(k):<17} {v:>10.1f} {'—':>10}")
        for k, v in sorted(cpu["tg"].items()):
            print(f"  tg{str(k):<17} {v:>10.1f} {1000/v:>10.1f}")
        print()

    # ── NPU vs CPU comparison ──
    if npu_file.exists() and cpu_file.exists():
        print("─" * 72)
        print("  NPU vs CPU Speedup")
        print("─" * 72)
        print(f"  {'Test':<20} {'CPU':>10} {'NPU':>10} {'Speedup':>10}")
        print(f"  {'─'*20} {'─'*10} {'─'*10} {'─'*10}")
        for k in sorted(set(npu["pp"].keys()) & set(cpu["pp"].keys())):
            s = npu["pp"][k] / cpu["pp"][k] if cpu["pp"][k] > 0 else 0
            print(f"  pp{str(k):<17} {cpu['pp'][k]:>10.1f} {npu['pp'][k]:>10.1f} {s:>9.1f}x")
        for k in sorted(set(npu["tg"].keys()) & set(cpu["tg"].keys())):
            s = npu["tg"][k] / cpu["tg"][k] if cpu["tg"][k] > 0 else 0
            print(f"  tg{str(k):<17} {cpu['tg'][k]:>10.1f} {npu['tg'][k]:>10.1f} {s:>9.1f}x")
        print()

    # ── Multimodal omni benchmark ──
    omni_log = RESULTS_DIR / "llama_omni_multimodal_npu.log"
    if omni_log.exists():
        omni = parse_omni_log(omni_log)
        print("─" * 72)
        print("  Multimodal Omni Inference — CANN/NPU (audio+vision, --no-tts)")
        print("─" * 72)
        if omni["prefills_s"]:
            print(f"  Rounds: {omni['n_rounds']}")
            print(f"  Prefill (system): {omni['prefills_s'][0]:.3f}s")
            for i, p in enumerate(omni["prefills_s"][1:], 1):
                print(f"  Prefill round {i}:  {p:.3f}s")
            avg_pf = sum(omni["prefills_s"][1:]) / max(len(omni["prefills_s"]) - 1, 1)
            print(f"  Avg prefill (per round): {avg_pf:.3f}s")
        if omni["vision_encode_ms"]:
            avg_vis = sum(omni["vision_encode_ms"]) / len(omni["vision_encode_ms"])
            print(f"  Vision encode (avg): {avg_vis:.1f}ms")
        if omni["overview_encode_ms"]:
            avg_ov = sum(omni["overview_encode_ms"]) / len(omni["overview_encode_ms"])
            print(f"  Overview encode (avg): {avg_ov:.1f}ms")
        print()

    # ── Summary ──
    print("─" * 72)
    print("  Key Metrics Summary (NPU)")
    print("─" * 72)
    if npu_file.exists():
        npu = parse_llama_bench(npu_file)
        if 128 in npu["tg"]:
            tpot = 1000 / npu["tg"][128]
            print(f"  TPOT (tg128):    {tpot:.1f} ms/token")
        if 256 in npu["tg"]:
            tpot = 1000 / npu["tg"][256]
            print(f"  TPOT (tg256):    {tpot:.1f} ms/token")
        if 512 in npu["tg"]:
            tpot = 1000 / npu["tg"][512]
            print(f"  TPOT (tg512):    {tpot:.1f} ms/token")
        if 128 in npu["pp"]:
            print(f"  PP throughput:   {npu['pp'][128]:.1f} tok/s")
        if 128 in npu["tg"]:
            print(f"  TG throughput:   {npu['tg'][128]:.1f} tok/s")
    if omni_log.exists():
        omni = parse_omni_log(omni_log)
        if omni["vision_encode_ms"]:
            print(f"  Vision encode:   {sum(omni['vision_encode_ms'])/len(omni['vision_encode_ms']):.1f} ms/image")
        if omni["prefills_s"]:
            avg_pf = sum(omni["prefills_s"][1:]) / max(len(omni["prefills_s"]) - 1, 1)
            print(f"  Multimodal prefill: {avg_pf:.3f} s/round")
    print()
    print("=" * 72)

if __name__ == "__main__":
    main()
