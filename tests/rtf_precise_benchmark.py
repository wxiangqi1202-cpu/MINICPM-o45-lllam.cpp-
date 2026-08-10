#!/usr/bin/env python3
"""
精确 SPEAK 生成阶段 RTF 基准测试

严格区分三个阶段：
  - LISTEN：无音频输出
  - SPEAK 生成：VPM+APM+LLM+TTS+T2W 全链路运行（优化目标）
  - SPEAK 尾部：LLM 已结束，仅 TTS/T2W 排空（排除）

RTF = 音频 chunk 生成耗时 / 音频 chunk 时长
  - 生成耗时 = 服务端 T2W 线程相邻 chunk 输出的时间间隔（pipeline 吞吐）
  - chunk 时长 = 输出音频时长（24kHz float32）

同时采集 per-stage 耗时（VPM/APM/LLM/TTS/T2W）用于瓶颈分析。
"""
import base64, json, time, os, re, sys, threading, subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import websocket

# ========== 配置 ==========
BACKEND_URL = "ws://localhost:28099/backend"
SESSION_DIR = "/home/wxq/MINICPM-llama/demo/data/sessions/dc711e15fa5fc5123f682048f7fbcbde"
SESSION_FRAME_OFFSET = 32
SESSION_FRAME_LIMIT = 20
REF_AUDIO = "/home/wxq/MINICPM-llama/demo/tests/cases/common/ref_audio/BH-Ref-HT-F224-Ref06_82_U001_话题_3_348s-355s.wav"
SYSTEM_PROMPT = "你是一个音视频双工助手。用户一旦说话，请立即开始连续、详细地描述当前画面并给出建议，每次回复至少二百个汉字，在完整回答结束前不要停止说话。"
FRAME_INTERVAL = 1.0     # 每帧间隔 1 秒（模拟实时流式）
RECV_TIMEOUT = 5         # 单次接收超时
IDLE_EXIT_S = 8          # 连续 8 秒无消息则退出 recv 循环
DOCKER_CONTAINER = "omni-spec"

# ========== 工具函数 ==========
def load_audio(path):
    sr, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = max(abs(info.min), info.max)
        data = data.astype(np.float32) / scale
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

def load_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

# ========== 加载测试数据 ==========
print("Loading test data...")
ref = load_audio(REF_AUDIO)
ref_b64 = base64.b64encode(ref.tobytes()).decode()

audio_frames = []
video_frames = []
input_index = 0
with open(os.path.join(SESSION_DIR, "stream.jsonl"), encoding="utf-8") as stream_file:
    for line in stream_file:
        event = json.loads(line)
        frame = event.get("frame", {})
        if event.get("dir") != "up" or frame.get("type") != "input.append":
            continue
        if input_index < SESSION_FRAME_OFFSET:
            input_index += 1
            continue
        input_data = frame.get("input", {})
        audio_path = input_data.get("audio", "").replace("@blob/", "")
        audio_frames.append(load_audio(os.path.join(SESSION_DIR, "blob", audio_path)))
        images = input_data.get("video_frames", [])
        image_path = images[0].replace("@blob/", "") if images else ""
        video_frames.append(load_image_b64(os.path.join(SESSION_DIR, "blob", image_path)) if image_path else None)
        if len(audio_frames) >= SESSION_FRAME_LIMIT:
            break

NUM_FRAMES = len(audio_frames)
print(f"  Loaded {len(audio_frames)} frames ({sum(1 for v in video_frames if v)} with video)")

# ========== 清空 docker 日志 ==========
print("Clearing docker logs for clean capture...")
# 记录精确时间戳用于 --since 过滤
log_since = subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S"], capture_output=True, text=True).stdout.strip()
print(f"  Log filter since: {log_since}")

# ========== 连接 backend ==========
print(f"Connecting to {BACKEND_URL}...")
ws = websocket.WebSocket()
ws.connect(BACKEND_URL, timeout=60)
ws.settimeout(60)  # session.init 需要较长超时（graph 编译）

t0 = time.perf_counter()

# Session init
ws.send(json.dumps({
    "type": "session.init",
    "payload": {
        "mode": "full_duplex",
        "use_tts": True,
        "ref_audio": ref_b64,
        "system_prompt": SYSTEM_PROMPT,
        "config": {"force_listen_count": 3},
    }
}))
resp = json.loads(ws.recv())
t_init = time.perf_counter() - t0
print(f"  Session init: {t_init:.2f}s - {resp.get('type')}")
if resp.get("type") != "session.created":
    print(json.dumps(resp, ensure_ascii=False)[:500])
    sys.exit(1)

t0 = time.perf_counter()

# 切换为短超时用于流式接收
ws.settimeout(RECV_TIMEOUT)

# ========== 发送 + 接收 ==========
stop = threading.Event()
send_log = []

def sender():
    for i in range(min(NUM_FRAMES, len(audio_frames))):
        if stop.is_set():
            return
        msg = {"type": "input.append", "input": {"audio": base64.b64encode(audio_frames[i].tobytes()).decode()}}
        if video_frames[i]:
            msg["input"]["video_frames"] = [video_frames[i]]
        ws.send(json.dumps(msg))
        send_log.append((i, time.perf_counter() - t0))
        time.sleep(FRAME_INTERVAL)
    print(f"  All {NUM_FRAMES} frames sent at {time.perf_counter()-t0:.1f}s")

threading.Thread(target=sender, daemon=True).start()

# 接收循环
client_audio_chunks = []  # (timestamp, chunk_duration_s, raw_size)
client_text_events = []
client_listen_events = []
client_done_events = []
msg_count = 0
last_msg_ts = 0
max_wait = NUM_FRAMES * FRAME_INTERVAL + 20  # 等所有输出完成

while True:
    try:
        raw = ws.recv()
    except websocket.WebSocketTimeoutException:
        idle = time.perf_counter() - t0 - last_msg_ts
        if idle > IDLE_EXIT_S:
            print(f"  [idle exit] {idle:.1f}s without messages, stopping recv loop")
            break
        continue
    except Exception as e:
        print(f"  [recv error] {e}")
        break
    if not raw:
        break

    msg = json.loads(raw)
    mtype = msg.get("type", "")
    ts = time.perf_counter() - t0
    last_msg_ts = ts
    msg_count += 1

    if mtype == "response.output.delta":
        kind = msg.get("kind", "")
        if kind == "audio":
            audio_bytes = base64.b64decode(msg.get("audio", "")) if msg.get("audio") else b""
            chunk_dur = len(audio_bytes) / 4 / 24000  # float32 24kHz
            client_audio_chunks.append((ts, chunk_dur, len(audio_bytes)))
        elif kind == "text":
            client_text_events.append((ts, msg.get("text", "")))
        elif kind == "listen":
            client_listen_events.append(ts)
    elif mtype == "response.done":
        client_done_events.append((ts, msg.get("reason", "")))
    elif mtype == "error":
        print(f"  [error] {json.dumps(msg)[:200]}")
        break

    # 超时退出：连续 IDLE_EXIT_S 秒无消息则退出
    if ts > max_wait and not any(te[1] for te in client_text_events[-3:]):
        break
    if ts > max_wait + 10:
        break

stop.set()
ws.close()
print(f"\n  Session ended at {time.perf_counter()-t0:.1f}s, received {msg_count} messages")

# ========== 捕获 docker 日志 ==========
print("\nCapturing server logs...")
log_result = subprocess.run(
    ["docker", "logs", "--since", log_since, DOCKER_CONTAINER],
    capture_output=True, text=True, timeout=30
)
server_logs = log_result.stdout + log_result.stderr
print(f"  Captured {len(server_logs)} bytes of logs")

# ========== 解析服务端日志 ==========
# T2W 日志: T2W线程: wav_N.wav | Xs audio | Yms inference | RTF=Z | t=Tms | queue_wait=Wms
t2w_pattern = re.compile(
    r'(\d{2}:\d{2}:\d{2}\.\d{3}) T2W线程: wav_(\d+)\.wav \| ([\d.]+)s audio \| ([\d.]+)ms inference \| RTF=([\d.]+) \| t=([\d.]+)ms \| queue_wait=([\d.]+)ms'
)
t2w_chunks = []
for m in t2w_pattern.finditer(server_logs):
    hours, minutes, seconds = m.group(1).split(":")
    timestamp_ms = (int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * 1000
    t2w_chunks.append({
        'timestamp_ms': timestamp_ms,
        'wav_idx': int(m.group(2)),
        'audio_dur': float(m.group(3)),
        'inference_ms': float(m.group(4)),
        'rtf_t2w': float(m.group(5)),
        't_cumulative_ms': float(m.group(6)),
        'queue_wait_ms': float(m.group(7)),
    })

# generation_done 标记（SPEAK 轮次结束）
done_pattern = re.compile(r'generation_done\.flag.*last_wav=(\d+)')
round_ends = [int(m.group(1)) for m in done_pattern.finditer(server_logs)]

# LLM decode 日志: [prof] llm decode n_past=A->B tokens=C ms=D listen=E
llm_decode_pattern = re.compile(
    r'\[prof\] llm decode n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+) listen=(\d)'
)
llm_decodes = []
for m in llm_decode_pattern.finditer(server_logs):
    llm_decodes.append({
        'n_past_start': int(m.group(1)),
        'n_past_end': int(m.group(2)),
        'tokens': int(m.group(3)),
        'ms': float(m.group(4)),
        'listen': int(m.group(5)),
    })

# LLM prefill 日志
llm_prefill_pattern = re.compile(
    r'\[prof\] llm prefill \(fused\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)'
)
llm_prefills = []
for m in llm_prefill_pattern.finditer(server_logs):
    llm_prefills.append({
        'n_past_start': int(m.group(1)),
        'n_past_end': int(m.group(2)),
        'tokens': int(m.group(3)),
        'ms': float(m.group(4)),
    })

# encoder 日志: [prof] encoder index=N VPM=Xms APM=Yms wall=Zms
encoder_pattern = re.compile(
    r'\[prof\] encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms'
)
encoders = []
for m in encoder_pattern.finditer(server_logs):
    encoders.append({
        'index': int(m.group(1)),
        'vpm_ms': float(m.group(2)),
        'apm_ms': float(m.group(3)),
        'wall_ms': float(m.group(4)),
    })

# TTS timing 日志: [DUPLEX_TTS_TIMING] chunk=N tokens=T total=Xms per_tok=Yms
tts_pattern = re.compile(
    r'\[DUPLEX_TTS_TIMING\] chunk=(\d+) tokens=(\d+) total=([\d.]+)ms per_tok=([\d.]+)ms'
)
tts_chunks = []
for m in tts_pattern.finditer(server_logs):
    tts_chunks.append({
        'chunk': int(m.group(1)),
        'tokens': int(m.group(2)),
        'total_ms': float(m.group(3)),
        'per_tok_ms': float(m.group(4)),
    })

ws_frame_pattern = re.compile(
    r'\[prof\] ws frame: prefill=([\d.]+)ms generate=([\d.]+)ms drain=([\d.]+)ms total=([\d.]+)ms text=(\d+)'
)
ws_frames = []
for m in ws_frame_pattern.finditer(server_logs):
    ws_frames.append({
        'prefill_ms': float(m.group(1)),
        'generate_ms': float(m.group(2)),
        'drain_ms': float(m.group(3)),
        'total_ms': float(m.group(4)),
        'text_tokens': int(m.group(5)),
    })

# ========== 分析 ==========
print("\n" + "=" * 70)
print("SPEAK 生成阶段 RTF 精确测试报告")
print("=" * 70)

print(f"\n--- 服务端日志解析 ---")
print(f"  T2W chunks: {len(t2w_chunks)}")
print(f"  LLM decodes: {len(llm_decodes)} (listen=0: {sum(1 for d in llm_decodes if d['listen']==0)}, listen=1: {sum(1 for d in llm_decodes if d['listen']==1)})")
print(f"  LLM prefills: {len(llm_prefills)}")
print(f"  Encoder frames: {len(encoders)}")
print(f"  TTS chunks: {len(tts_chunks)}")
print(f"  WS frames: {len(ws_frames)} (SPEAK: {sum(1 for f in ws_frames if f['text_tokens'] > 0)})")
print(f"  SPEAK 轮次结束标记: {round_ends}")

# 识别 SPEAK 尾部 chunk：每轮最后一个 wav（generation_done 之前的那个）
tail_wav_indices = set(round_ends)

# 分类 T2W chunks
speak_gen_chunks = []  # SPEAK 生成
speak_tail_chunks = []  # SPEAK 尾部
round_idx = 0
for c in t2w_chunks:
    c['round_idx'] = round_idx
    if c['wav_idx'] in tail_wav_indices:
        c['phase'] = 'TAIL'
        speak_tail_chunks.append(c)
        round_idx += 1
    else:
        c['phase'] = 'GEN'
        speak_gen_chunks.append(c)

print(f"\n--- T2W chunk 分类 ---")
print(f"  SPEAK 生成 chunks: {len(speak_gen_chunks)}")
print(f"  SPEAK 尾部 chunks: {len(speak_tail_chunks)}")

speak_ws_frames = [frame for frame in ws_frames if frame['text_tokens'] > 0]
compute_rtfs = []
compute_totals = []
for frame, chunk in zip(speak_ws_frames, t2w_chunks):
    if chunk['phase'] != 'GEN' or chunk['audio_dur'] <= 0:
        continue
    compute_totals.append(frame['total_ms'])
    compute_rtfs.append(frame['total_ms'] / (chunk['audio_dur'] * 1000))

print(f"\n{'=' * 70}")
print("SPEAK→WAV 计算 RTF（WS frame total / 实际音频时长）")
print(f"{'=' * 70}")
if compute_rtfs:
    compute_arr = np.array(compute_rtfs)
    total_arr = np.array(compute_totals)
    print(f"  样本数: {len(compute_arr)}")
    print(f"  RTF mean={np.mean(compute_arr):.4f} median={np.median(compute_arr):.4f} min={np.min(compute_arr):.4f} max={np.max(compute_arr):.4f}")
    print(f"  total mean={np.mean(total_arr):.1f}ms median={np.median(total_arr):.1f}ms")
else:
    print("  无有效 SPEAK 生成样本")

# ========== 服务端 pipeline RTF 计算 ==========
# 使用 T2W t= 字段计算 inter-chunk gap（服务端时间，排除网络延迟）
print(f"\n{'=' * 70}")
print("服务端流式吞吐 RTF（T2W inter-chunk gap / chunk 时长）")
print(f"{'=' * 70}")

def calc_pipeline_rtf(chunks, label):
    if len(chunks) < 2:
        print(f"\n  [{label}] 样本不足 ({len(chunks)} chunks)")
        return []

    rtfs = []
    print(f"\n  [{label}] ({len(chunks)} chunks)")
    print(f"  {'wav':>4} {'audio_s':>8} {'gap_ms':>8} {'infer_ms':>9} {'qwait_ms':>9} {'RTF':>7} {'phase':>8}")

    for i, c in enumerate(chunks):
        same_generation = (
            i > 0
            and c['phase'] == 'GEN'
            and chunks[i - 1]['phase'] == 'GEN'
            and c['round_idx'] == chunks[i - 1]['round_idx']
        )
        if i == 0 or (label == "SPEAK生成" and not same_generation):
            gap_ms = None
            rtf = None
        else:
            gap_ms = c['timestamp_ms'] - chunks[i - 1]['timestamp_ms']
            dur_ms = c['audio_dur'] * 1000
            rtf = gap_ms / dur_ms if dur_ms > 0 else 0
            rtfs.append(rtf)

        phase = c['phase']
        gap_str = f"{gap_ms:.1f}" if gap_ms else "-"
        rtf_str = f"{rtf:.4f}" if rtf else "-"
        print(f"  {c['wav_idx']:4d} {c['audio_dur']:8.2f} {gap_str:>8} {c['inference_ms']:9.1f} {c['queue_wait_ms']:9.1f} {rtf_str:>7} {phase:>8}")

    if rtfs:
        rtfs_arr = np.array(rtfs)
        # 跳过第一个（pipeline 填充）
        if len(rtfs_arr) > 1:
            rtfs_hot = rtfs_arr[1:]
        else:
            rtfs_hot = rtfs_arr
        print(f"\n  [{label}] 统计（排除首个 pipeline 填充 chunk）:")
        print(f"    样本数:  {len(rtfs_hot)}")
        print(f"    均值:    {np.mean(rtfs_hot):.4f}")
        print(f"    中位数:  {np.median(rtfs_hot):.4f}")
        print(f"    P25:     {np.percentile(rtfs_hot, 25):.4f}")
        print(f"    P75:     {np.percentile(rtfs_hot, 75):.4f}")
        print(f"    Min:     {np.min(rtfs_hot):.4f}")
        print(f"    Max:     {np.max(rtfs_hot):.4f}")
    return rtfs

all_rtfs = calc_pipeline_rtf(t2w_chunks, "ALL")
gen_rtfs = calc_pipeline_rtf(speak_gen_chunks, "SPEAK生成")

# ========== T2W-only RTF 统计 ==========
print(f"\n{'=' * 70}")
print("T2W 单阶段 RTF（inference_time / audio_duration）")
print(f"{'=' * 70}")

gen_t2w_rtfs = [c['rtf_t2w'] for c in speak_gen_chunks if c['wav_idx'] not in tail_wav_indices]
if gen_t2w_rtfs:
    arr = np.array(gen_t2w_rtfs)
    # 排除第一个（冷启动）
    if len(arr) > 1:
        arr_hot = arr[1:]
    else:
        arr_hot = arr
    print(f"\n  SPEAK 生成 T2W-only RTF ({len(arr_hot)} chunks, 排除首个):")
    print(f"    均值:    {np.mean(arr_hot):.4f}")
    print(f"    中位数:  {np.median(arr_hot):.4f}")
    print(f"    Min:     {np.min(arr_hot):.4f}")
    print(f"    Max:     {np.max(arr_hot):.4f}")

# ========== Per-stage 耗时统计 ==========
print(f"\n{'=' * 70}")
print("Per-stage 耗时统计（SPEAK 生成阶段）")
print(f"{'=' * 70}")

if encoders:
    vpm_ms = [e['vpm_ms'] for e in encoders if e['vpm_ms'] > 0]
    apm_ms = [e['apm_ms'] for e in encoders]
    wall_ms = [e['wall_ms'] for e in encoders]
    print(f"\n  Encoder ({len(encoders)} frames):")
    print(f"    VPM:  mean={np.mean(vpm_ms):.1f}ms  median={np.median(vpm_ms):.1f}ms  (non-zero: {len(vpm_ms)} frames)")
    print(f"    APM:  mean={np.mean(apm_ms):.1f}ms  median={np.median(apm_ms):.1f}ms")
    print(f"    Wall: mean={np.mean(wall_ms):.1f}ms  median={np.median(wall_ms):.1f}ms")

if llm_prefills:
    pf_ms = [p['ms'] for p in llm_prefills]
    print(f"\n  LLM Prefill ({len(llm_prefills)} calls):")
    print(f"    mean={np.mean(pf_ms):.1f}ms  median={np.median(pf_ms):.1f}ms")

if llm_decodes:
    speak_decodes = [d for d in llm_decodes if d['listen'] == 0]
    listen_decodes = [d for d in llm_decodes if d['listen'] == 1]
    if speak_decodes:
        dec_ms = [d['ms'] for d in speak_decodes]
        print(f"\n  LLM Decode - SPEAK ({len(speak_decodes)} calls, listen=0):")
        print(f"    mean={np.mean(dec_ms):.1f}ms  median={np.median(dec_ms):.1f}ms")
    if listen_decodes:
        dec_ms = [d['ms'] for d in listen_decodes]
        print(f"  LLM Decode - LISTEN ({len(listen_decodes)} calls, listen=1):")
        print(f"    mean={np.mean(dec_ms):.1f}ms  median={np.median(dec_ms):.1f}ms")

if tts_chunks:
    tts_ms = [t['total_ms'] for t in tts_chunks]
    print(f"\n  TTS ({len(tts_chunks)} chunks):")
    print(f"    mean={np.mean(tts_ms):.1f}ms  median={np.median(tts_ms):.1f}ms")

if t2w_chunks:
    gen_infer = [c['inference_ms'] for c in speak_gen_chunks]
    if gen_infer:
        print(f"\n  T2W Inference - SPEAK生成 ({len(gen_infer)} chunks):")
        if len(gen_infer) > 1:
            gen_infer_hot = gen_infer[1:]
        else:
            gen_infer_hot = gen_infer
        print(f"    mean={np.mean(gen_infer_hot):.1f}ms  median={np.median(gen_infer_hot):.1f}ms")
    tail_infer = [c['inference_ms'] for c in speak_tail_chunks]
    if tail_infer:
        print(f"  T2W Inference - SPEAK尾部 ({len(tail_infer)} chunks):")
        print(f"    mean={np.mean(tail_infer):.1f}ms  median={np.median(tail_infer):.1f}ms")

# ========== 客户端 RTF ==========
print(f"\n{'=' * 70}")
print("客户端 RTF（inter-chunk gap / chunk 时长，含网络延迟）")
print(f"{'=' * 70}")

if len(client_audio_chunks) >= 2:
    client_rtfs = []
    print(f"\n  {'#':>3} {'Time(s)':>8} {'Gap(ms)':>8} {'Dur(ms)':>8} {'RTF':>7}")
    for i, (ts, dur, sz) in enumerate(client_audio_chunks):
        if i > 0:
            gap = (ts - client_audio_chunks[i-1][0]) * 1000
            dur_ms = dur * 1000
            rtf = gap / dur_ms if dur_ms > 0 else 0
            client_rtfs.append(rtf)
            print(f"  {i:3d} {ts:8.2f} {gap:8.1f} {dur_ms:8.0f} {rtf:7.4f}")
        else:
            print(f"  {i:3d} {ts:8.2f} {'-':>8} {dur*1000:8.0f} {'-':>7}")

    if client_rtfs:
        arr = np.array(client_rtfs)
        if len(arr) > 2:
            arr_hot = arr[2:]  # 跳过前2个 pipeline 填充
        elif len(arr) > 1:
            arr_hot = arr[1:]
        else:
            arr_hot = arr
        print(f"\n  客户端 RTF 统计（跳过前2 pipeline填充）:")
        print(f"    样本数:  {len(arr_hot)}")
        print(f"    均值:    {np.mean(arr_hot):.4f}")
        print(f"    中位数:  {np.median(arr_hot):.4f}")
        print(f"    Min:     {np.min(arr_hot):.4f}")
        print(f"    Max:     {np.max(arr_hot):.4f}")

# ========== 汇总 ==========
print(f"\n{'=' * 70}")
print("汇总")
print(f"{'=' * 70}")

if client_text_events:
    full_text = "".join(t for _, t in client_text_events)
    print(f"\n  模型输出文本: {full_text[:300]}")
print(f"\n  客户端音频 chunks: {len(client_audio_chunks)}")
print(f"  客户端 listen 事件: {len(client_listen_events)}")
print(f"  服务端 T2W chunks: {len(t2w_chunks)}")
print(f"  服务端 SPEAK 生成 chunks: {len(speak_gen_chunks)}")
print(f"  服务端 SPEAK 尾部 chunks: {len(speak_tail_chunks)}")

if compute_rtfs:
    compute_arr = np.array(compute_rtfs)
    print(f"\n  >>> SPEAK→WAV 计算 RTF (median) = {np.median(compute_arr):.4f}")
    print(f"  >>> SPEAK→WAV 计算 RTF (mean)   = {np.mean(compute_arr):.4f}")

if gen_rtfs and len(gen_rtfs) > 1:
    gen_rtfs_hot = np.array(gen_rtfs[1:])
    print(f"\n  >>> SPEAK 流式吞吐 RTF (median) = {np.median(gen_rtfs_hot):.4f}")
    print(f"  >>> SPEAK 流式吞吐 RTF (mean)   = {np.mean(gen_rtfs_hot):.4f}")

if gen_t2w_rtfs and len(gen_t2w_rtfs) > 1:
    t2w_hot = np.array(gen_t2w_rtfs[1:])
    print(f"  >>> SPEAK 生成阶段 T2W-only RTF (median) = {np.median(t2w_hot):.4f}")

print(f"\n{'=' * 70}")
