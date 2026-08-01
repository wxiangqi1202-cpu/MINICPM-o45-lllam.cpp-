#!/usr/bin/env python3
"""Diagnostic: print ALL WS events received during full-duplex."""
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
        data = resample_poly(data, 16000//g, sr//g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

ref = load_audio_float32_16k("/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav")
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

d = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case/"
frames = []
for f in sorted(os.listdir(d))[:8]:
    if f.endswith(".wav"):
        frames.append(load_audio_float32_16k(os.path.join(d, f)))

ws = websocket.WebSocket()
ws.connect("ws://localhost:28099/backend", timeout=60)
ws.settimeout(300)

t0 = time.perf_counter()
ws.send(json.dumps({"type":"session.init","payload":{"mode":"full_duplex","use_tts":True,"ref_audio":ref_b64}}))
resp = json.loads(ws.recv())
print(f"[{time.perf_counter()-t0:.1f}s] {resp.get('type')}")
if resp.get("type") != "session.created":
    print(json.dumps(resp, ensure_ascii=False)[:500]); sys.exit(1)

stop = threading.Event()
def sender():
    for i, frame in enumerate(frames):
        if stop.is_set(): return
        ws.send(json.dumps({"type":"input.append","input":{"audio":base64.b64encode(frame.tobytes()).decode()}}))
        time.sleep(1.0)
    print(f"[{time.perf_counter()-t0:.1f}s] all frames sent")

threading.Thread(target=sender, daemon=True).start()

audio_total = 0
msg_count = 0
while True:
    try:
        raw = ws.recv()
    except Exception as e:
        print(f"[{time.perf_counter()-t0:.1f}s] recv error: {e}"); break
    if not raw: break
    msg = json.loads(raw)
    mtype = msg.get("type","")
    msg_count += 1
    ts = time.perf_counter()-t0
    if mtype == "response.output.delta":
        kind = msg.get("kind","")
        if kind == "text":
            print(f"[{ts:.1f}s] TEXT: {msg.get('text','')}")
        elif kind == "listen":
            print(f"[{ts:.1f}s] LISTEN")
        elif kind == "audio":
            a = msg.get("audio","")
            sz = len(base64.b64decode(a)) if a else 0
            audio_total += sz
            print(f"[{ts:.1f}s] AUDIO: {sz} bytes (total={audio_total})")
        else:
            print(f"[{ts:.1f}s] DELTA kind={kind}")
    elif mtype == "response.done":
        print(f"[{ts:.1f}s] DONE reason={msg.get('reason')}")
    elif mtype == "error":
        print(f"[{ts:.1f}s] ERROR: {json.dumps(msg,ensure_ascii=False)[:300]}")
        break
    elif mtype == "session.closed":
        print(f"[{ts:.1f}s] SESSION.CLOSED"); break
    else:
        print(f"[{ts:.1f}s] {mtype}")
    if msg_count > 100:
        print("Too many messages, stopping"); break

stop.set()
print(f"\nTotal audio received: {audio_total} bytes ({audio_total/4/24000:.2f}s)")
ws.close()
