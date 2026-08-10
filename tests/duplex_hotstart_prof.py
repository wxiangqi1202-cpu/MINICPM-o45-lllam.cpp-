#!/usr/bin/env python3
"""
Hot-start profiling test: sends audio+video frames to capture steady-state performance.
Sends 15+ frames so first few (cold) are followed by hot-start frames.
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

def load_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

# Load ref audio
ref = load_audio_float32_16k(
    "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
)
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

# Load test frames (audio + video)
d = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case/"
audio_frames = []
video_frames = []
for f in sorted(os.listdir(d)):
    if f.endswith(".wav"):
        idx = f.split("_")[-1].split(".")[0]
        audio_frames.append(load_audio_float32_16k(os.path.join(d, f)))
        jpg = f.replace(".wav", ".jpg")
        if os.path.exists(os.path.join(d, jpg)):
            video_frames.append(load_image_b64(os.path.join(d, jpg)))
        else:
            video_frames.append(None)

print(f"Loaded {len(audio_frames)} frames ({sum(1 for v in video_frames if v)} with video)")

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
stop = threading.Event()
send_log = []  # (frame_idx, timestamp, has_video)

def sender():
    """Send audio+video frames with 1s interval."""
    n = len(audio_frames)
    for i in range(n):
        if stop.is_set():
            return
        msg = {
            "type": "input.append",
            "input": {"audio": base64.b64encode(audio_frames[i].tobytes()).decode()}
        }
        # Send video every 3rd frame (matching production config)
        if video_frames[i] and i % 3 == 0:
            msg["input"]["video_frames"] = [video_frames[i]]
        ws.send(json.dumps(msg))
        send_log.append((i, time.perf_counter() - t0, bool(video_frames[i] and i % 3 == 0)))
        print(f"[{time.perf_counter()-t0:.1f}s] Sent frame {i} (video={'yes' if video_frames[i] and i%3==0 else 'no'})")
        time.sleep(1.0)
    print(f"[{time.perf_counter()-t0:.1f}s] All {n} frames sent")

threading.Thread(target=sender, daemon=True).start()

# Receive loop
audio_chunks = []
text_events = []
listen_events = []
done_events = []
msg_count = 0
max_msgs = 500
timeout_count = 0

while msg_count < max_msgs:
    try:
        raw = ws.recv()
    except websocket.WebSocketTimeoutException:
        timeout_count += 1
        if timeout_count > 5:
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
            audio_bytes = base64.b64decode(msg.get("audio", "")) if msg.get("audio") else b""
            chunk_duration = len(audio_bytes) / 4 / 24000
            audio_chunks.append((ts, len(audio_bytes), chunk_duration))
        elif kind == "text":
            text_events.append((ts, msg.get("text", "")))
        elif kind == "listen":
            listen_events.append((ts,))
    elif mtype == "response.done":
        done_events.append((ts, msg.get("reason", "")))
    elif mtype == "error":
        print(f"[{ts:.1f}s] ERROR: {json.dumps(msg)[:200]}")
        break

    if ts > 30:
        break

stop.set()
ws.close()

# === Analysis ===
print("\n" + "="*60)
print("HOT-START DUPLEX PERFORMANCE ANALYSIS")
print("="*60)

if audio_chunks:
    ttfa = audio_chunks[0][0]
    print(f"\nTime to first audio: {ttfa*1000:.0f} ms")
    print(f"Total audio chunks: {len(audio_chunks)}")
    total_audio = sum(c[2] for c in audio_chunks)
    print(f"Total audio duration: {total_audio:.2f}s")

    # Inter-chunk gaps (skip first 3 for hot-start)
    gaps = []
    for i in range(1, len(audio_chunks)):
        gap = audio_chunks[i][0] - audio_chunks[i-1][0]
        gaps.append(gap * 1000)

    if len(gaps) > 3:
        hot_gaps = gaps[3:]
        print(f"\nHot-start inter-chunk gaps (ms, after first 3):")
        print(f"  mean = {np.mean(hot_gaps):.1f}")
        print(f"  min  = {np.min(hot_gaps):.1f}")
        print(f"  max  = {np.max(hot_gaps):.1f}")
        print(f"  p50  = {np.percentile(hot_gaps, 50):.1f}")
        print(f"  p90  = {np.percentile(hot_gaps, 90):.1f}")

    # Per-chunk detail
    print(f"\nPer-chunk detail:")
    print(f"{'#':>3} {'Time(s)':>8} {'Gap(ms)':>8} {'ChunkDur(ms)':>12}")
    for i, (ts, sz, dur) in enumerate(audio_chunks[:30]):
        gap_str = f"{(ts - audio_chunks[i-1][0])*1000:.0f}" if i > 0 else "-"
        print(f"{i:3d} {ts:8.2f} {gap_str:>8} {dur*1000:12.0f}")

if text_events:
    full_text = "".join(t for _, t in text_events)
    print(f"\nText: {full_text[:200]}")
    print(f"First text at: {text_events[0][0]*1000:.0f} ms")

print(f"\nListen events: {len(listen_events)}")
print(f"Done events: {len(done_events)}")
for ts, reason in done_events:
    print(f"  [{ts:.1f}s] reason={reason}")

print(f"\nSend log:")
for idx, ts, has_video in send_log:
    print(f"  frame={idx} t={ts:.2f}s video={'yes' if has_video else 'no'}")
