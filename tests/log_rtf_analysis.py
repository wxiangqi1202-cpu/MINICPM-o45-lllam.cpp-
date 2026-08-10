#!/usr/bin/env python3
"""
从服务端日志精确分析 SPEAK 生成阶段 RTF

解析 docker logs 中的 per-stage 时间戳，计算：
1. Per-frame pipeline 耗时（从 encoder 到 T2W 输出）
2. Pipeline 吞吐 RTF（T2W 输出间隔 / chunk 时长）
3. Per-stage 耗时分布（VPM/APM/LLM/TTS/T2W）
4. 按每帧 token 数分组的 RTF 分布
"""
import re
import sys
import subprocess
import numpy as np
from collections import defaultdict

DOCKER_CONTAINER = "omni-spec"
SINCE = sys.argv[1] if len(sys.argv) > 1 else None

# 获取日志
cmd = ["docker", "logs"]
if SINCE:
    cmd += ["--since", SINCE]
cmd += [DOCKER_CONTAINER]
result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
logs = result.stdout + result.stderr

# ========== 解析日志时间戳 ==========
# T2W 日志格式: HH:MM:SS.mmm T2W线程: wav_N.wav | Xs audio | Yms inference | RTF=Z | t=Tms | queue_wait=Wms
t2w_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+T2W线程: wav_(\d+)\.wav \| ([\d.]+)s audio \| ([\d.]+)ms inference \| RTF=([\d.]+) \| t=([\d.]+)ms \| queue_wait=([\d.]+)ms'
)

# LLM decode: HH:MM:SS.mmm [prof] llm decode n_past=A->B tokens=C ms=D listen=E
llm_dec_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+\[prof\] llm decode n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+) listen=(\d)'
)

# LLM decode per-token: [prof] llm decode per-token: count=N sample=Xms eval=Yms sample_avg=Zms eval_avg=Wms overhead=Vms
llm_per_tok_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+\[prof\] llm decode per-token: count=(\d+) sample=([\d.]+)ms eval=([\d.]+)ms sample_avg=([\d.]+)ms eval_avg=([\d.]+)ms overhead=([\d.]+)ms'
)

# LLM prefill: HH:MM:SS.mmm [prof] llm prefill (fused) n_past=A->B tokens=C ms=D
llm_pf_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+\[prof\] llm prefill \(fused\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)'
)

# Encoder: HH:MM:SS.mmm [prof] encoder index=N VPM=Xms APM=Yms wall=Zms
enc_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+\[prof\] encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms'
)

# TTS timing: HH:MM:SS.mmm [DUPLEX_TTS_TIMING] chunk=N tokens=T total=Xms per_tok=Yms
tts_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+\[DUPLEX_TTS_TIMING\] chunk=(\d+) tokens=(\d+) total=([\d.]+)ms per_tok=([\d.]+)ms'
)

# ws frame: timestamp [prof] ws frame: prefill=Xms generate=Yms drain=Zms total=Wms text=N
ws_frame_re = re.compile(
    r'(\d+)\.(\d+)\.(\d+)\.(\d+)\s+I\s+\[prof\] ws frame: prefill=([\d.]+)ms generate=([\d.]+)ms drain=([\d.]+)ms total=([\d.]+)ms text=(\d+)'
)

# TTS Duplex after queue: marks llm_finish
tts_queue_re = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+TTS Duplex: after queue -.*llm_finish=(\d+).*llm_text.len=(\d+)'
)

# generation_done flag
done_re = re.compile(r'generation_done\.flag.*last_wav=(\d+)')

def ts_to_ms(ts):
    """HH:MM:SS.mmm -> milliseconds since midnight"""
    h, m, rest = ts.split(':')
    s, ms = rest.split('.')
    return int(h) * 3600000 + int(m) * 60000 + int(s) * 1000 + int(ms)

# ========== 解析所有日志 ==========
t2w_entries = []
for m in t2w_re.finditer(logs):
    t2w_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'ts_str': m.group(1),
        'wav': int(m.group(2)),
        'audio_dur': float(m.group(3)),
        'inference_ms': float(m.group(4)),
        'rtf': float(m.group(5)),
        't_cum': float(m.group(6)),
        'queue_wait': float(m.group(7)),
    })

llm_dec_entries = []
for m in llm_dec_re.finditer(logs):
    llm_dec_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'ts_str': m.group(1),
        'tokens': int(m.group(4)),
        'ms': float(m.group(5)),
        'listen': int(m.group(6)),
    })

llm_per_tok_entries = []
for m in llm_per_tok_re.finditer(logs):
    llm_per_tok_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'count': int(m.group(2)),
        'eval_ms': float(m.group(4)),
        'eval_avg': float(m.group(6)),
        'overhead': float(m.group(7)),
    })

llm_pf_entries = []
for m in llm_pf_re.finditer(logs):
    llm_pf_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'tokens': int(m.group(4)),
        'ms': float(m.group(5)),
    })

enc_entries = []
for m in enc_re.finditer(logs):
    enc_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'index': int(m.group(2)),
        'vpm': float(m.group(3)),
        'apm': float(m.group(4)),
        'wall': float(m.group(5)),
    })

tts_entries = []
for m in tts_re.finditer(logs):
    tts_entries.append({
        'ts': ts_to_ms(m.group(1)),
        'chunk': int(m.group(2)),
        'tokens': int(m.group(3)),
        'total_ms': float(m.group(4)),
        'per_tok': float(m.group(5)),
    })

ws_frame_entries = []
for m in ws_frame_re.finditer(logs):
    # 构造时间戳: MM:SS.mmm 格式, 转换为毫秒
    mm = int(m.group(1))
    ss = int(m.group(2))
    ms_val = int(m.group(3))
    total_ms = mm * 60000 + ss * 1000 + ms_val
    ws_frame_entries.append({
        'ts': total_ms,
        'prefill': float(m.group(5)),
        'generate': float(m.group(6)),
        'drain': float(m.group(7)),
        'total': float(m.group(8)),
        'text': int(m.group(9)),
    })

done_wavs = [int(m.group(1)) for m in done_re.finditer(logs)]

# ========== 输出解析结果 ==========
print("=" * 70)
print("服务端日志 RTF 分析报告")
print("=" * 70)

print(f"\n--- 日志条目数 ---")
print(f"  T2W outputs:       {len(t2w_entries)}")
print(f"  LLM decodes:       {len(llm_dec_entries)} (listen=0: {sum(1 for d in llm_dec_entries if d['listen']==0)}, listen=1: {sum(1 for d in llm_dec_entries if d['listen']==1)})")
print(f"  LLM per-token:     {len(llm_per_tok_entries)}")
print(f"  LLM prefills:      {len(llm_pf_entries)}")
print(f"  Encoder frames:    {len(enc_entries)}")
print(f"  TTS chunks:        {len(tts_entries)}")
print(f"  WS frames:         {len(ws_frame_entries)}")
print(f"  Round ends:        {done_wavs}")

# ========== WS Frame 分析（最全面的 per-frame 数据） ==========
print(f"\n{'=' * 70}")
print("WS Frame per-frame 耗时分析（SPEAK 生成阶段）")
print(f"{'=' * 70}")

if ws_frame_entries:
    # WS frame 包含 prefill + generate + drain
    # generate = LLM decode + TTS
    # drain = T2W
    # total = 全部
    totals = np.array([f['total'] for f in ws_frame_entries])
    generates = np.array([f['generate'] for f in ws_frame_entries])
    drains = np.array([f['drain'] for f in ws_frame_entries])
    prefills = np.array([f['prefill'] for f in ws_frame_entries])
    texts = np.array([f['text'] for f in ws_frame_entries])

    print(f"\n  总帧数: {len(ws_frame_entries)}")

    # 按音频时长 1.0s 计算 RTF（标准 chunk）
    chunk_dur_ms = 1000.0

    print(f"\n  --- Per-stage 耗时 (ms) ---")
    print(f"  {'Stage':<12} {'mean':>8} {'median':>8} {'p25':>8} {'p75':>8} {'min':>8} {'max':>8}")
    for name, arr in [("prefill", prefills), ("generate", generates), ("drain", drains), ("total", totals)]:
        print(f"  {name:<12} {np.mean(arr):8.1f} {np.median(arr):8.1f} {np.percentile(arr,25):8.1f} {np.percentile(arr,75):8.1f} {np.min(arr):8.1f} {np.max(arr):8.1f}")

    print(f"\n  --- RTF (total / 1000ms) ---")
    rtfs = totals / chunk_dur_ms
    print(f"    样本数:  {len(rtfs)}")
    print(f"    均值:    {np.mean(rtfs):.4f}")
    print(f"    中位数:  {np.median(rtfs):.4f}")
    print(f"    P25:     {np.percentile(rtfs, 25):.4f}")
    print(f"    P75:     {np.percentile(rtfs, 75):.4f}")
    print(f"    Min:     {np.min(rtfs):.4f}")
    print(f"    Max:     {np.max(rtfs):.4f}")

    # 按每帧 token 数分组
    print(f"\n  --- 按每帧 text token 数分组 ---")
    print(f"  {'tokens':>7} {'count':>6} {'gen_avg':>8} {'gen_med':>8} {'drain_avg':>8} {'total_avg':>10} {'total_med':>10} {'RTF_avg':>8} {'RTF_med':>8}")
    by_tokens = defaultdict(list)
    for f in ws_frame_entries:
        by_tokens[f['text']].append(f)

    for n_tokens in sorted(by_tokens.keys()):
        group = by_tokens[n_tokens]
        gens = np.array([f['generate'] for f in group])
        drns = np.array([f['drain'] for f in group])
        tots = np.array([f['total'] for f in group])
        rtfs_g = tots / chunk_dur_ms
        print(f"  {n_tokens:7d} {len(group):6d} {np.mean(gens):8.1f} {np.median(gens):8.1f} {np.mean(drns):8.1f} {np.mean(tots):10.1f} {np.median(tots):10.1f} {np.mean(rtfs_g):8.4f} {np.median(rtfs_g):8.4f}")

# ========== T2W 输出间隔分析（pipeline 吞吐 RTF） ==========
print(f"\n{'=' * 70}")
print("T2W 输出间隔分析（pipeline 吞吐 RTF）")
print(f"{'=' * 70}")

if len(t2w_entries) >= 2:
    # 按时间排序
    t2w_sorted = sorted(t2w_entries, key=lambda x: x['ts'])

    # 计算相邻 T2W 输出的时间间隔
    gaps = []
    for i in range(1, len(t2w_sorted)):
        gap_ms = t2w_sorted[i]['ts'] - t2w_sorted[i-1]['ts']
        dur_ms = t2w_sorted[i]['audio_dur'] * 1000
        if gap_ms > 0 and dur_ms > 0:
            rtf = gap_ms / dur_ms
            gaps.append({
                'gap_ms': gap_ms,
                'dur_ms': dur_ms,
                'rtf': rtf,
                'wav': t2w_sorted[i]['wav'],
                'inference': t2w_sorted[i]['inference_ms'],
                'queue_wait': t2w_sorted[i]['queue_wait'],
                'audio_dur': t2w_sorted[i]['audio_dur'],
            })

    # 排除跨轮次的间隔（gap > 5s 视为不同会话/轮次）
    same_session_gaps = [g for g in gaps if g['gap_ms'] < 5000]

    if same_session_gaps:
        rtfs_pipe = np.array([g['rtf'] for g in same_session_gaps])
        gaps_ms = np.array([g['gap_ms'] for g in same_session_gaps])

        print(f"\n  总 T2W 输出: {len(t2w_sorted)}")
        print(f"  有效间隔（<5s）: {len(same_session_gaps)}")

        print(f"\n  --- Pipeline 吞吐 RTF（T2W 输出间隔 / chunk 时长）---")
        print(f"    样本数:  {len(rtfs_pipe)}")
        print(f"    均值:    {np.mean(rtfs_pipe):.4f}")
        print(f"    中位数:  {np.median(rtfs_pipe):.4f}")
        print(f"    P25:     {np.percentile(rtfs_pipe, 25):.4f}")
        print(f"    P75:     {np.percentile(rtfs_pipe, 75):.4f}")
        print(f"    Min:     {np.min(rtfs_pipe):.4f}")
        print(f"    Max:     {np.max(rtfs_pipe):.4f}")

        print(f"\n  --- 间隔时间分布 (ms) ---")
        print(f"    均值:    {np.mean(gaps_ms):.1f}")
        print(f"    中位数:  {np.median(gaps_ms):.1f}")
        print(f"    P25:     {np.percentile(gaps_ms, 25):.1f}")
        print(f"    P75:     {np.percentile(gaps_ms, 75):.1f}")

        # 前 20 个间隔的详情
        print(f"\n  --- 前 20 个间隔详情 ---")
        print(f"  {'wav':>4} {'gap_ms':>8} {'dur_ms':>8} {'infer_ms':>9} {'qwait_ms':>9} {'RTF':>7}")
        for g in same_session_gaps[:20]:
            print(f"  {g['wav']:4d} {g['gap_ms']:8.1f} {g['dur_ms']:8.0f} {g['inference']:9.1f} {g['queue_wait']:9.1f} {g['rtf']:7.4f}")

# ========== Per-stage 详细统计 ==========
print(f"\n{'=' * 70}")
print("Per-stage 详细统计")
print(f"{'=' * 70}")

if enc_entries:
    vpm_vals = [e['vpm'] for e in enc_entries if e['vpm'] > 0]
    apm_vals = [e['apm'] for e in enc_entries]
    wall_vals = [e['wall'] for e in enc_entries]
    print(f"\n  Encoder ({len(enc_entries)} frames, VPM non-zero: {len(vpm_vals)}):")
    if vpm_vals:
        vpm_arr = np.array(vpm_vals)
        print(f"    VPM:  mean={np.mean(vpm_arr):.1f}  median={np.median(vpm_arr):.1f}  min={np.min(vpm_arr):.1f}  max={np.max(vpm_arr):.1f}")
    apm_arr = np.array(apm_vals)
    print(f"    APM:  mean={np.mean(apm_arr):.1f}  median={np.median(apm_arr):.1f}  min={np.min(apm_arr):.1f}  max={np.max(apm_arr):.1f}")
    wall_arr = np.array(wall_vals)
    print(f"    Wall: mean={np.mean(wall_arr):.1f}  median={np.median(wall_arr):.1f}  min={np.min(wall_arr):.1f}  max={np.max(wall_arr):.1f}")

if llm_pf_entries:
    pf_ms = np.array([e['ms'] for e in llm_pf_entries])
    print(f"\n  LLM Prefill ({len(llm_pf_entries)} calls):")
    print(f"    mean={np.mean(pf_ms):.1f}  median={np.median(pf_ms):.1f}  min={np.min(pf_ms):.1f}  max={np.max(pf_ms):.1f}")

if llm_dec_entries:
    speak_decs = [d for d in llm_dec_entries if d['listen'] == 0]
    if speak_decs:
        dec_ms = np.array([d['ms'] for d in speak_decs])
        dec_toks = np.array([d['tokens'] for d in speak_decs])
        print(f"\n  LLM Decode - SPEAK ({len(speak_decs)} calls, listen=0):")
        print(f"    耗时:  mean={np.mean(dec_ms):.1f}  median={np.median(dec_ms):.1f}  min={np.min(dec_ms):.1f}  max={np.max(dec_ms):.1f}")
        print(f"    Tokens: mean={np.mean(dec_toks):.1f}  median={np.median(dec_toks):.0f}  min={np.min(dec_toks):.0f}  max={np.max(dec_toks):.0f}")

        # 按 token 数分组
        print(f"\n    按 token 数分组:")
        print(f"    {'tokens':>7} {'count':>6} {'ms_avg':>8} {'ms_med':>8} {'ms_per_tok':>11}")
        by_tok = defaultdict(list)
        for d in speak_decs:
            by_tok[d['tokens']].append(d['ms'])
        for t in sorted(by_tok.keys()):
            vals = np.array(by_tok[t])
            print(f"    {t:7d} {len(vals):6d} {np.mean(vals):8.1f} {np.median(vals):8.1f} {np.mean(vals)/t:11.1f}")

if llm_per_tok_entries:
    eval_avgs = np.array([e['eval_avg'] for e in llm_per_tok_entries])
    overheads = np.array([e['overhead'] for e in llm_per_tok_entries])
    print(f"\n  LLM Per-token ({len(llm_per_tok_entries)} calls):")
    print(f"    eval_avg:  mean={np.mean(eval_avgs):.2f}  median={np.median(eval_avgs):.2f}  (ms/token)")
    print(f"    overhead:  mean={np.mean(overheads):.1f}  median={np.median(overheads):.1f}  (ms/frame)")

if tts_entries:
    tts_ms = np.array([e['total_ms'] for e in tts_entries])
    print(f"\n  TTS ({len(tts_entries)} chunks):")
    print(f"    mean={np.mean(tts_ms):.1f}  median={np.median(tts_ms):.1f}  min={np.min(tts_ms):.1f}  max={np.max(tts_ms):.1f}")

if t2w_entries:
    t2w_infer = np.array([e['inference_ms'] for e in t2w_entries])
    t2w_rtf = np.array([e['rtf'] for e in t2w_entries])
    t2w_dur = np.array([e['audio_dur'] for e in t2w_entries])
    print(f"\n  T2W ({len(t2w_entries)} chunks):")
    print(f"    inference: mean={np.mean(t2w_infer):.1f}  median={np.median(t2w_infer):.1f}  min={np.min(t2w_infer):.1f}  max={np.max(t2w_infer):.1f}")
    print(f"    RTF:       mean={np.mean(t2w_rtf):.4f}  median={np.median(t2w_rtf):.4f}  min={np.min(t2w_rtf):.4f}  max={np.max(t2w_rtf):.4f}")
    print(f"    audio_dur: mean={np.mean(t2w_dur):.3f}  median={np.median(t2w_dur):.3f}  (s)")

# ========== 汇总 ==========
print(f"\n{'=' * 70}")
print("汇总")
print(f"{'=' * 70}")

if ws_frame_entries:
    totals = np.array([f['total'] for f in ws_frame_entries])
    rtfs = totals / 1000.0
    print(f"\n  WS Frame 总 RTF (total/chunk_dur):")
    print(f"    median = {np.median(rtfs):.4f}")
    print(f"    mean   = {np.mean(rtfs):.4f}")

if t2w_entries:
    t2w_rtf = np.array([e['rtf'] for e in t2w_entries])
    print(f"\n  T2W-only RTF (inference/chunk_dur):")
    print(f"    median = {np.median(t2w_rtf):.4f}")
    print(f"    mean   = {np.mean(t2w_rtf):.4f}")

if same_session_gaps:
    rtfs_pipe = np.array([g['rtf'] for g in same_session_gaps])
    print(f"\n  Pipeline 吞吐 RTF (T2W输出间隔/chunk_dur):")
    print(f"    median = {np.median(rtfs_pipe):.4f}")
    print(f"    mean   = {np.mean(rtfs_pipe):.4f}")

# 瓶颈分析
if ws_frame_entries:
    generates = np.array([f['generate'] for f in ws_frame_entries])
    drains = np.array([f['drain'] for f in ws_frame_entries])
    print(f"\n  瓶颈分析:")
    print(f"    generate (LLM+TTS): median={np.median(generates):.1f}ms")
    print(f"    drain (T2W):        median={np.median(drains):.1f}ms")
    if np.median(generates) > np.median(drains):
        print(f"    >>> 瓶颈在 NPU7 (LLM+TTS)，不是 T2W")
    else:
        print(f"    >>> 瓶颈在 NPU0 (T2W)")

print(f"\n{'=' * 70}")
