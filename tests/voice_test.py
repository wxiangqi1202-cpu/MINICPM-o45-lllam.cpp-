#!/usr/bin/env python3
"""
Send an audio question, collect TTS voice response, save as WAV for playback.
"""
import base64, json, sys, time, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import websocket
import wave

def load_audio_f32_16k(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1: data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000)
        data = resample_poly(data, 16000//g, sr//g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)

# Paths
REF = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
INPUT_AUDIO = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/audio_test_case/audio_test_case_0000.wav"
OUT_WAV = "/home/wxq/MINICPM-llama/tts_output.wav"

# Load ref audio for voice cloning
ref = load_audio_f32_16k(REF)
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")
print(f"  ref audio: {len(ref)} samples ({len(ref)/16000:.1f}s)")

# Load input audio (the question)
inp = load_audio_f32_16k(INPUT_AUDIO)
inp_b64 = base64.b64encode(inp.tobytes()).decode("ascii")
print(f"  input audio: {len(inp)} samples ({len(inp)/16000:.1f}s)")

# Connect
ws = websocket.WebSocket()
ws.connect("ws://localhost:28099/backend", timeout=60)
ws.settimeout(120)
print(f"  connected")

# Session init: turn_based + TTS + voice clone
t0 = time.perf_counter()
ws.send(json.dumps({
    "type": "session.init",
    "payload": {"mode": "turn_based", "use_tts": True, "ref_audio": ref_b64}
}))
resp = json.loads(ws.recv())
if resp.get("type") != "session.created":
    print(f"  init failed: {json.dumps(resp, ensure_ascii=False)[:300]}")
    sys.exit(1)
print(f"  session created in {time.perf_counter()-t0:.1f}s")

# Send audio question with TTS
t_send = time.perf_counter()
ws.send(json.dumps({
    "type": "input.append",
    "input": {
        "messages": [{"role": "user", "content": [{"type": "audio", "audio": inp_b64}]}],
        "streaming": True,
        "use_tts_template": True,
        "generation": {"max_new_tokens": 256}
    }
}))

# Collect response
text_parts = []
audio_float32 = np.array([], dtype=np.float32)
first_text_t = None
first_audio_t = None

while True:
    try:
        raw = ws.recv()
    except Exception as e:
        print(f"\n  recv error: {e}")
        break
    if not raw:
        break
    msg = json.loads(raw)
    mtype = msg.get("type", "")
    if mtype == "response.output.delta":
        kind = msg.get("kind", "")
        if kind == "text":
            t = msg.get("text", "")
            if t:
                if first_text_t is None:
                    first_text_t = time.perf_counter()
                text_parts.append(t)
                sys.stdout.write(t)
                sys.stdout.flush()
        elif kind == "audio":
            a = msg.get("audio", "")
            if a:
                if first_audio_t is None:
                    first_audio_t = time.perf_counter()
                raw_bytes = base64.b64decode(a)
                samples = np.frombuffer(raw_bytes, dtype=np.float32)
                audio_float32 = np.concatenate([audio_float32, samples])
    elif mtype == "response.done":
        t_done = time.perf_counter()
        # Also check response.done.audio
        done_audio = msg.get("audio", "")
        if done_audio:
            raw_bytes = base64.b64decode(done_audio)
            samples = np.frombuffer(raw_bytes, dtype=np.float32)
            audio_float32 = np.concatenate([audio_float32, samples])
        break
    elif mtype == "error":
        print(f"\n  error: {json.dumps(msg, ensure_ascii=False)[:300]}")
        break

ws.close()

full_text = "".join(text_parts)
print()
print(f"  {'='*50}")
print(f"  回复文本: {full_text[:300]}")
print(f"  文本长度: {len(full_text)} 字符")
if first_text_t:
    print(f"  首文本延迟: {first_text_t - t_send:.2f}s")
if first_audio_t:
    print(f"  首音频延迟: {first_audio_t - t_send:.2f}s")
print(f"  总耗时: {t_done - t_send:.2f}s")

# Save TTS audio as WAV (24kHz, 16-bit, mono)
if len(audio_float32) > 0:
    # Clip and convert to int16
    clipped = np.clip(audio_float32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(OUT_WAV, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)  # 16-bit
        w.setframerate(24000)
        w.writeframes(pcm16.tobytes())
    dur = len(audio_float32) / 24000
    print(f"  TTS 音频: {len(audio_float32)} samples = {dur:.2f}s")
    print(f"  RTF: {(t_done - t_send) / dur:.2f}" if dur > 0 else "")
    print(f"  已保存: {OUT_WAV}")
    print(f"\n  >>> 请用以下命令播放:")
    print(f"  aplay {OUT_WAV}")
    print(f"  # 或")
    print(f"  ffplay {OUT_WAV}")
else:
    print(f"  WARNING: 没有收到 TTS 音频!")
