import base64, json, threading, time, os, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import websocket

def load_audio(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1: data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000); data = resample_poly(data, 16000//g, sr//g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

ref = load_audio("llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav")
ref_b64 = base64.b64encode(ref.tobytes()).decode()
d = "llama.cpp-omni/tools/omni/assets/test_case/duplex_omni_test_case/"
# Load ALL wav files (not just first 8 mixed with jpg)
wav_files = sorted([f for f in os.listdir(d) if f.endswith(".wav")])
frames = [load_audio(os.path.join(d, f)) for f in wav_files]
print(f"Loaded {len(frames)} wav frames")

ws = websocket.WebSocket()
ws.connect("ws://localhost:28099/backend", timeout=60)
ws.settimeout(300)
t0 = time.perf_counter()
ws.send(json.dumps({"type":"session.init","payload":{"mode":"full_duplex","use_tts":True,"ref_audio":ref_b64}}))
resp = json.loads(ws.recv())
print(f"[{time.perf_counter()-t0:.1f}s] {resp.get('type')}")
if resp.get("type") != "session.created": sys.exit(1)

stop = threading.Event()
def sender():
    for i, frame in enumerate(frames):
        if stop.is_set(): return
        ws.send(json.dumps({"type":"input.append","input":{"audio":base64.b64encode(frame.tobytes()).decode()}}))
        time.sleep(1.0)
    print(f"[{time.perf_counter()-t0:.1f}s] all {len(frames)} frames sent")

threading.Thread(target=sender, daemon=True).start()
audio_total = 0; done_count = 0; listen_count = 0; text_msgs = 0
while True:
    try: raw = ws.recv()
    except Exception as e: print(f"[{time.perf_counter()-t0:.1f}s] recv error: {e}"); break
    if not raw: break
    msg = json.loads(raw); mtype = msg.get("type",""); ts = time.perf_counter()-t0
    if mtype == "response.output.delta":
        kind = msg.get("kind","")
        if kind == "text": text_msgs += 1; print(f"[{ts:.1f}s] TEXT#{text_msgs}: {msg.get('text','')}")
        elif kind == "listen": listen_count += 1; print(f"[{ts:.1f}s] LISTEN#{listen_count}")
        elif kind == "audio":
            sz = len(base64.b64decode(msg.get("audio","") or "")); audio_total += sz
    elif mtype == "response.done":
        done_count += 1; print(f"[{ts:.1f}s] DONE#{done_count} reason={msg.get('reason')}")
        if done_count >= 5: break
    elif mtype == "error": print(f"[{ts:.1f}s] ERROR: {json.dumps(msg,ensure_ascii=False)[:200]}"); break
    elif mtype == "session.closed": print(f"[{ts:.1f}s] CLOSED"); break
stop.set()
print(f"\nDone:{done_count} Listen:{listen_count} Text:{text_msgs} Audio:{audio_total}B ({audio_total/4/24000:.1f}s)")
ws.close()
