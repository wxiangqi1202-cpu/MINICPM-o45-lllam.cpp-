#!/usr/bin/env python3
"""
Full-duplex pipeline performance measurement.
Measures: time-to-first-audio, inter-chunk gap, total audio vs wall clock.
"""
import base64, json, sys, threading, time, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import websocket

def load_audio_float32_16k(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

# Load ref audio
ref = load_audio_float32_16k(
    "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
)
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

# Load test audio frames
d = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case/"
frames = []
for f in sorted(os.listdir(d))[:10]:
    if f.endswith(".wav"):
        frames.append(load_audio_float32_16k(os.path.join(d, f)))

print(f"Loaded {len(frames)} audio frames")

# Connect
ws = websocket.WebSocket()
ws.connect("ws://localhost:28099/backend", timeout=60)
ws.settimeout(120)

t0 = time.perf_counter()

# Init session
ws.send(json.dumps({
    "type": "session.init",
    "payload": {"mode": "full_duplex", "use_tts": True, "ref_audio": ref_b64}
}))
resp = json.loads(ws.recv())
t_init = time.perf_counter() - t0
print(f"Session init: {t_init:.2f}s - {resp.get('type')}")
if resp.get("type") != "session.created":
    print(json.dumps(resp, ensure_ascii=False)[:500])
    sys.exit(1)

# Tracking
audio_chunks = []  # (timestamp, bytes_size, cumulative_audio_duration)
text_events = []   # (timestamp, text)
listen_events = [] # (timestamp,)
done_events = []   # (timestamp, reason)
stop = threading.Event()

def sender():
    """Send audio frames with 1s interval (simulating real-time mic input)."""
    for i, frame in enumerate(frames):
        if stop.is_set():
            return
        ws.send(json.dumps({
            "type": "input.append",
            "input": {"audio": base64.b64encode(frame.tobytes()).decode()}
        }))
        time.sleep(1.0)
    print(f"[{time.perf_counter()-t0:.1f}s] All {len(frames)} frames sent")

threading.Thread(target=sender, daemon=True).start()

# Receive loop
cumulative_audio_sec = 0.0
msg_count = 0
max_msgs = 300
timeout_count = 0

while msg_count < max_msgs:
    try:
        raw = ws.recv()
    except websocket.WebSocketTimeoutException:
        timeout_count += 1
        if timeout_count > 3:
            print("Timeout, stopping")
            break
        continue
    except Exception as e:
        print(f"recv error: {e}")
        break
    if not raw:
        break

    msg = json.loads(raw)
    mtype = msg.get("type", "")
    msg_count += 1
    ts = time.perf_counter() - t0

    if mtype == "response.output.delta":
        kind = msg.get("kind", "")
        if kind == "audio":
            audio_b64 = msg.get("audio", "")
            audio_bytes = base64.b64decode(audio_b64) if audio_b64 else b""
            chunk_duration = len(audio_bytes) / 4 / 24000  # float32 24kHz
            cumulative_audio_sec += chunk_duration
            audio_chunks.append((ts, len(audio_bytes), cumulative_audio_sec))
        elif kind == "text":
            text_events.append((ts, msg.get("text", "")))
        elif kind == "listen":
            listen_events.append((ts,))
    elif mtype == "response.done":
        done_events.append((ts, msg.get("reason", "")))
    elif mtype == "error":
        print(f"[{ts:.1f}s] ERROR: {json.dumps(msg)[:200]}")
        break

    # Stop after receiving enough audio or after 60s
    if ts > 60:
        break

stop.set()
ws.close()

# === Analysis ===
print("\n" + "="*60)
print("FULL DUPLEX PERFORMANCE ANALYSIS")
print("="*60)

if not audio_chunks:
    print("NO AUDIO RECEIVED!")
    sys.exit(1)

# Time to first audio
ttfa = audio_chunks[0][0]
print(f"\nTime to first audio: {ttfa*1000:.0f} ms")

# Inter-chunk gaps
gaps = []
for i in range(1, len(audio_chunks)):
    gap = audio_chunks[i][0] - audio_chunks[i-1][0]
    gaps.append(gap)

# Audio chunk durations
chunk_durations = [c[1] / 4 / 24000 for c in audio_chunks]

print(f"\nTotal audio chunks: {len(audio_chunks)}")
print(f"Total audio duration: {cumulative_audio_sec:.2f}s")
print(f"Wall clock time: {audio_chunks[-1][0]:.2f}s")

if gaps:
    gaps_ms = [g * 1000 for g in gaps]
    print(f"\nInter-chunk gaps (ms):")
    print(f"  mean = {np.mean(gaps_ms):.1f}")
    print(f"  min  = {np.min(gaps_ms):.1f}")
    print(f"  max  = {np.max(gaps_ms):.1f}")
    print(f"  p50  = {np.percentile(gaps_ms, 50):.1f}")
    print(f"  p90  = {np.percentile(gaps_ms, 90):.1f}")
    print(f"  p99  = {np.percentile(gaps_ms, 99):.1f}")

    # Chunks where gap > audio_duration (stuttering)
    stutter_count = 0
    for i, gap in enumerate(gaps):
        chunk_dur = chunk_durations[i]  # previous chunk's audio duration
        if gap > chunk_dur * 1.5:  # gap significantly larger than content
            stutter_count += 1

    print(f"\n  Stutter events (gap > 1.5x chunk duration): {stutter_count}/{len(gaps)}")

# Per-chunk detail (first 20)
print(f"\nPer-chunk detail (first 20):")
print(f"{'#':>3} {'Time(s)':>8} {'Gap(ms)':>8} {'ChunkDur(ms)':>12} {'AudioBytes':>10}")
for i, (ts, sz, cum) in enumerate(audio_chunks[:20]):
    gap_str = f"{(ts - audio_chunks[i-1][0])*1000:.0f}" if i > 0 else "-"
    chunk_dur_ms = sz / 4 / 24000 * 1000
    print(f"{i:3d} {ts:8.2f} {gap_str:>8} {chunk_dur_ms:12.0f} {sz:10d}")

# Text events
if text_events:
    print(f"\nText events: {len(text_events)}")
    full_text = "".join(t for _, t in text_events)
    print(f"  Full text: {full_text[:200]}")
    print(f"  First text at: {text_events[0][0]*1000:.0f} ms")

# Listen events
print(f"\nListen events: {len(listen_events)}")
print(f"Done events: {len(done_events)}")
for ts, reason in done_events:
    print(f"  [{ts:.1f}s] reason={reason}")

# Pipeline health summary
print(f"\n{'='*60}")
print("DIAGNOSIS:")
if gaps:
    mean_gap = np.mean(gaps_ms)
    mean_chunk_dur = np.mean(chunk_durations) * 1000
    print(f"  Mean chunk audio duration: {mean_chunk_dur:.0f} ms")
    print(f"  Mean inter-chunk gap: {mean_gap:.0f} ms")
    ratio = mean_gap / mean_chunk_dur if mean_chunk_dur > 0 else float('inf')
    print(f"  Gap/Duration ratio: {ratio:.2f}")
    if ratio > 1.5:
        print(f"  >>> STUTTERING: pipeline produces audio slower than playback")
        print(f"  >>> Need {mean_gap:.0f}ms to produce {mean_chunk_dur:.0f}ms of audio")
    elif ratio > 1.0:
        print(f"  >>> MARGINAL: barely keeping up with real-time")
    else:
        print(f"  >>> HEALTHY: pipeline faster than real-time")
