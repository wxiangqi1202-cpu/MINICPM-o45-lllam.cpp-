#!/usr/bin/env python3
"""
Generate multiple TTS test outputs with different inputs.
Save each as separate WAV for comparison.
Also tracks audio chunk timing to detect gaps/stuttering.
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

REF = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
HOST = "localhost"
PORT = 28099

ref = load_audio_f32_16k(REF)
ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

# Test cases: text questions (no audio input needed, just TTS output)
test_cases = [
    ("text_intro", "用两句话介绍一下你自己"),
    ("text_weather", "今天天气怎么样？请简短回答"),
    ("text_story", "讲一个简短的笑话"),
]

for name, question in test_cases:
    print(f"\n{'='*60}")
    print(f"Test: {name}")
    print(f"Question: {question}")
    print(f"{'='*60}")

    ws = websocket.WebSocket()
    ws.connect(f"ws://{HOST}:{PORT}/backend", timeout=60)
    ws.settimeout(120)

    t0 = time.perf_counter()
    ws.send(json.dumps({
        "type": "session.init",
        "payload": {"mode": "turn_based", "use_tts": True, "ref_audio": ref_b64}
    }))
    resp = json.loads(ws.recv())
    if resp.get("type") != "session.created":
        print(f"  init failed: {json.dumps(resp, ensure_ascii=False)[:300]}")
        ws.close()
        continue
    print(f"  session created in {time.perf_counter()-t0:.1f}s")

    t_send = time.perf_counter()
    ws.send(json.dumps({
        "type": "input.append",
        "input": {
            "messages": [{"role": "user", "content": question}],
            "streaming": True,
            "use_tts_template": True,
            "generation": {"max_new_tokens": 200}
        }
    }))

    text_parts = []
    audio_chunks = []  # (timestamp, samples) for gap analysis
    first_text_t = None
    first_audio_t = None

    while True:
        try:
            raw = ws.recv()
        except Exception as e:
            print(f"\n  recv error: {e}")
            break
        if not raw: break
        msg = json.loads(raw)
        mtype = msg.get("type", "")
        if mtype == "response.output.delta":
            kind = msg.get("kind", "")
            if kind == "text":
                t = msg.get("text", "")
                if t:
                    if first_text_t is None: first_text_t = time.perf_counter()
                    text_parts.append(t)
                    sys.stdout.write(t)
                    sys.stdout.flush()
            elif kind == "audio":
                a = msg.get("audio", "")
                if a:
                    now = time.perf_counter()
                    if first_audio_t is None: first_audio_t = now
                    raw_bytes = base64.b64decode(a)
                    samples = np.frombuffer(raw_bytes, dtype=np.float32)
                    audio_chunks.append((now, samples))
        elif mtype == "response.done":
            t_done = time.perf_counter()
            done_audio = msg.get("audio", "")
            if done_audio:
                samples = np.frombuffer(base64.b64decode(done_audio), dtype=np.float32)
                audio_chunks.append((t_done, samples))
            break
        elif mtype == "error":
            print(f"\n  error: {json.dumps(msg, ensure_ascii=False)[:300]}")
            break

    ws.close()
    full_text = "".join(text_parts)
    print()

    # Analyze audio chunks for gaps
    all_audio = np.array([], dtype=np.float32)
    chunk_gaps = []
    prev_end_t = None
    for ts, samples in audio_chunks:
        all_audio = np.concatenate([all_audio, samples])
        if prev_end_t is not None:
            gap_ms = (ts - prev_end_t) * 1000
            chunk_gaps.append(gap_ms)
        prev_end_t = ts

    dur = len(all_audio) / 24000
    total_t = t_done - t_send if 't_done' in dir() else 0

    print(f"  回复: {full_text[:200]}")
    print(f"  文本: {len(full_text)}字符")
    if first_text_t: print(f"  首文本: {first_text_t - t_send:.2f}s")
    if first_audio_t: print(f"  首音频: {first_audio_t - t_send:.2f}s")
    print(f"  总耗时: {total_t:.2f}s")
    print(f"  音频: {dur:.2f}s ({len(audio_chunks)} chunks)")
    if dur > 0: print(f"  RTF: {total_t / dur:.2f}")

    # Gap analysis
    if chunk_gaps:
        print(f"  Chunk间隔: min={min(chunk_gaps):.0f}ms max={max(chunk_gaps):.0f}ms avg={np.mean(chunk_gaps):.0f}ms")
        big_gaps = [g for g in chunk_gaps if g > 300]
        if big_gaps:
            print(f"  ⚠️ 大间隔(>300ms): {len(big_gaps)}次, max={max(big_gaps):.0f}ms")
        else:
            print(f"  ✓ 无大间隔")

    # Save WAV
    out_path = f"/home/wxq/MINICPM-llama/tts_{name}.wav"
    if len(all_audio) > 0:
        clipped = np.clip(all_audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        with wave.open(out_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm16.tobytes())
        print(f"  已保存: {out_path}")

    time.sleep(1)

print(f"\n{'='*60}")
print("所有测试完成！播放命令：")
for name, _ in test_cases:
    print(f"  aplay /home/wxq/MINICPM-llama/tts_{name}.wav")
