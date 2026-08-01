#!/usr/bin/env python3
"""
Synchronous full-duplex test: send one frame, wait for response, then send next.
Breaks on LISTEN or response.done, whichever comes first.
"""
import base64, json, sys, time, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import websocket

def load_audio_float32_16k(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1: data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000)
        data = resample_poly(data, 16000//g, sr//g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

ref = load_audio_float32_16k("/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav")
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

d = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case/"
frames = []
for f in sorted(os.listdir(d)):
    if f.endswith(".wav"):
        frames.append(load_audio_float32_16k(os.path.join(d, f)))
frames = frames[:10]
print(f"Loaded {len(frames)} frames")

ws = websocket.WebSocket()
ws.connect("ws://localhost:28099/backend", timeout=60)
ws.settimeout(30)

t0 = time.perf_counter()
ws.send(json.dumps({"type":"session.init","payload":{"mode":"full_duplex","use_tts":True,"ref_audio":ref_b64}}))
resp = json.loads(ws.recv())
print(f"[{time.perf_counter()-t0:.1f}s] {resp.get('type')}")
if resp.get("type") != "session.created":
    print(json.dumps(resp, ensure_ascii=False)[:500]); sys.exit(1)

total_audio = 0
for i, frame in enumerate(frames):
    t_send = time.perf_counter()
    audio_b64 = base64.b64encode(frame.tobytes()).decode("ascii")
    ws.send(json.dumps({"type":"input.append","input":{"audio":audio_b64}}))
    print(f"\n--- Frame {i} sent at {time.perf_counter()-t0:.1f}s ---")

    frame_text = ""
    frame_audio = 0
    got_listen = False
    while True:
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            print(f"  [timeout after {time.perf_counter()-t_send:.1f}s]")
            break
        except Exception as e:
            print(f"  [error: {e}]")
            break
        if not raw: break
        msg = json.loads(raw)
        mtype = msg.get("type","")
        if mtype == "response.output.delta":
            kind = msg.get("kind","")
            if kind == "text":
                t = msg.get("text","")
                if t:
                    frame_text += t
                    sys.stdout.write(t); sys.stdout.flush()
            elif kind == "listen":
                got_listen = True
                print(f"  [LISTEN at {time.perf_counter()-t0:.1f}s]")
                # Pure LISTEN: no response.done will come, break immediately
                break
            elif kind == "audio":
                a = msg.get("audio","")
                if a:
                    sz = len(base64.b64decode(a))
                    frame_audio += sz
                    total_audio += sz
                    print(f"  [AUDIO {sz}B at {time.perf_counter()-t0:.1f}s]")
        elif mtype == "response.done":
            print(f"\n  [DONE at {time.perf_counter()-t0:.1f}s] text={len(frame_text)}ch audio={frame_audio}B")
            break
        elif mtype == "error":
            print(f"  [ERROR: {json.dumps(msg,ensure_ascii=False)[:300]}]")
            break
        elif mtype == "session.closed":
            print(f"  [SESSION.CLOSED]")
            sys.exit(0)

print(f"\n=== Summary: total_audio={total_audio}B ({total_audio/4/24000:.2f}s) ===")
ws.close()
