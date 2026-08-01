#!/usr/bin/env python3
"""
Benchmark: baseline vs draft-simple speculative decoding.
Uses llama-completion with timing output parsing.
Multiple prompts + repetitions for robust measurement.
"""
import subprocess, json, re, os, statistics, time
from pathlib import Path

BUILD = "/workspace/MINICPM-llama/llama.cpp-omni/build/bin"
F16 = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf"
DRAFT = "/workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/Qwen3-0.6B-Q8_0.gguf"
R = Path("/mnt/nvme1/wxq/MINICPM-llama/minicpm_omni_benchmark/results")
OUT = R / "specdecode_benchmark.json"

PROMPTS = [
    ("short", "The capital of France is"),
    ("medium", "Write a short essay about artificial intelligence and its impact on society. Discuss both positive and negative aspects."),
    ("long", "Explain the concept of quantum computing. Start with the basic principles of quantum mechanics, then describe how qubits work, how quantum gates operate, and what kinds of problems quantum computers might solve. Include comparisons with classical computing and discuss current limitations."),
]

def run_completion(prompt, n_tokens, use_draft=False, draft_max=5, timeout=180):
    """Run llama-completion and parse timing output."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{BUILD}:{env.get('LD_LIBRARY_PATH','')}"
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"

    if use_draft:
        env["LLAMA_ARG_SPEC_DRAFT_MODEL"] = DRAFT
        env["LLAMA_ARG_SPEC_DRAFT_N_MAX"] = str(draft_max)
        env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] = "0"
        env["LLAMA_ARG_SPEC_DRAFT_THREADS"] = "32"
        env["LLAMA_ARG_SPEC_TYPE"] = "draft-simple"

    cmd = [
        f"{BUILD}/llama-completion",
        "-m", F16,
        "-ngl", "99",
        "-fa", "1",
        "-p", prompt,
        "-n", str(n_tokens),
        "--ignore-eos",
    ]

    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    wall = time.time() - t0

    if result.returncode != 0:
        return {"error": result.stderr[:200]}

    output = result.stdout + result.stderr

    # Parse timing lines
    # Example: "eval time =    5264.32 ms /   255 runs   (   20.64 ms per token,    48.44 tokens per second)"
    # And:     "prompt eval time =      61.76 ms /    28 tokens (    2.21 ms per token,   453.38 tokens per second)"
    # And:     "total time =    5494.21 ms /   283 tokens"

    ttft_ms = 0
    eval_ms = 0
    eval_runs = 0
    total_ms = 0
    total_tokens = 0
    prompt_tokens = 0
    gen_tokens = 0

    m = re.search(r"prompt eval time =\s+([\d.]+)\s+ms\s*/\s+(\d+)\s+tokens", output)
    if m:
        ttft_ms = float(m.group(1))
        prompt_tokens = int(m.group(2))

    m = re.search(r"eval time =\s+([\d.]+)\s+ms\s*/\s+(\d+)\s+runs", output)
    if m:
        eval_ms = float(m.group(1))
        eval_runs = int(m.group(2))

    m = re.search(r"total time =\s+([\d.]+)\s+ms\s*/\s+(\d+)\s+tokens", output)
    if m:
        total_ms = float(m.group(1))
        total_tokens = int(m.group(2))

    gen_tokens = total_tokens - prompt_tokens if total_tokens > prompt_tokens else 0

    # Calculate real TPOT (total eval time / generated tokens)
    tpot_ms = eval_ms / gen_tokens if gen_tokens > 0 else 0
    throughput = gen_tokens / (total_ms / 1000) if total_ms > 0 else 0

    # Draft acceptance: gen_tokens / eval_runs = tokens per run
    acceptance = gen_tokens / eval_runs if eval_runs > 0 else 0

    return {
        "ttft_ms": ttft_ms,
        "eval_ms": eval_ms,
        "eval_runs": eval_runs,
        "total_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "tpot_ms": tpot_ms,
        "throughput_tps": throughput,
        "acceptance": acceptance,
        "wall_s": wall,
    }

def main():
    print("=" * 84)
    print("  Speculative Decoding Benchmark: Baseline vs Draft-Simple (Qwen3-0.6B)")
    print("  F16+FA, NPU 2, Ascend 910B2")
    print("=" * 84)

    N_GEN = 256
    REPS = 3
    all_results = []

    for prompt_name, prompt_text in PROMPTS:
        print(f"\n  Prompt: {prompt_name} ({len(prompt_text)} chars)")

        # Baseline (no draft)
        print(f"    Baseline (no draft):", end=" ", flush=True)
        base_results = []
        for rep in range(REPS):
            r = run_completion(prompt_text, N_GEN, use_draft=False)
            if "error" not in r:
                base_results.append(r)
        if base_results:
            avg_tpot = statistics.mean(r["tpot_ms"] for r in base_results)
            avg_ttft = statistics.mean(r["ttft_ms"] for r in base_results)
            avg_tps = statistics.mean(r["throughput_tps"] for r in base_results)
            print(f"TTFT={avg_ttft:.1f}ms TPOT={avg_tpot:.1f}ms TG={avg_tps:.1f}tok/s")
            all_results.append({"test": f"baseline_{prompt_name}", "ttft": avg_ttft,
                               "tpot": avg_tpot, "tps": avg_tps, "details": base_results})
        else:
            print("FAILED")

        # With draft-simple
        for dmax in [3, 5, 8]:
            print(f"    Draft-simple (dmax={dmax}):", end=" ", flush=True)
            draft_results = []
            for rep in range(REPS):
                r = run_completion(prompt_text, N_GEN, use_draft=True, draft_max=dmax)
                if "error" not in r:
                    draft_results.append(r)
            if draft_results:
                avg_tpot = statistics.mean(r["tpot_ms"] for r in draft_results)
                avg_ttft = statistics.mean(r["ttft_ms"] for r in draft_results)
                avg_tps = statistics.mean(r["throughput_tps"] for r in draft_results)
                avg_acc = statistics.mean(r["acceptance"] for r in draft_results)
                speedup = avg_tps / avg_tps if False else 0
                # Get baseline tps for comparison
                base_tps = all_results[-1]["tps"] if all_results else 1
                speedup = avg_tps / base_tps
                print(f"TTFT={avg_ttft:.1f}ms TPOT={avg_tpot:.1f}ms TG={avg_tps:.1f}tok/s "
                      f"acc={avg_acc:.2f}t/run {speedup:.2f}x")
                all_results.append({"test": f"draft_dmax{dmax}_{prompt_name}", "ttft": avg_ttft,
                                   "tpot": avg_tpot, "tps": avg_tps, "acceptance": avg_acc,
                                   "speedup": speedup, "details": draft_results})
            else:
                print("FAILED")

    # Summary
    print("\n" + "=" * 84)
    print("  Summary")
    print("=" * 84)
    print(f"  {'Test':<30} {'TTFT(ms)':>9} {'TPOT(ms)':>9} {'TG(tok/s)':>10} {'Acc':>6} {'Speedup':>8}")
    print(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*10} {'-'*6} {'-'*8}")

    # Group by prompt
    for prompt_name, _ in PROMPTS:
        base_key = f"baseline_{prompt_name}"
        base = next((r for r in all_results if r["test"] == base_key), None)
        if base:
            print(f"  {base_key:<30} {base['ttft']:>9.1f} {base['tpot']:>9.1f} "
                  f"{base['tps']:>10.1f} {'—':>6} {'1.00x':>8}")
        for dmax in [3, 5, 8]:
            key = f"draft_dmax{dmax}_{prompt_name}"
            r = next((rr for rr in all_results if rr["test"] == key), None)
            if r:
                acc = r.get("acceptance", 0)
                sp = r.get("speedup", 0)
                print(f"  {key:<30} {r['ttft']:>9.1f} {r['tpot']:>9.1f} "
                      f"{r['tps']:>10.1f} {acc:>5.2f} {sp:>7.2f}x")

    with open(OUT, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Saved: {OUT}")
    print("=" * 84)

if __name__ == "__main__":
    main()
