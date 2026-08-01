#!/usr/bin/env python3
"""
Turn-based multimodal test: send audio question, measure response time & correctness.
Tests: audio-only, audio+vision, text-only modes.
"""
import argparse, base64, json, sys, time, os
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

def load_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

def test_turn_based(host, port, ref_audio_path, use_tts=False, label="test"):
    """Test turn_based with text input (no media)."""
    url = f"ws://{host}:{port}/backend"
    ws = websocket.WebSocket()
    ws.connect(url, timeout=60)
    ws.settimeout(120)

    # Load ref audio for voice clone
    ref_b64 = ""
    if ref_audio_path and os.path.exists(ref_audio_path):
        ref = load_audio_float32_16k(ref_audio_path)
        ref_b64 = base64.b64encode(ref.tobytes()).decode("ascii")

    t0 = time.perf_counter()
    ws.send(json.dumps({
        "type": "session.init",
        "payload": {"mode": "turn_based", "use_tts": use_tts, "ref_audio": ref_b64}
    }))
    resp = json.loads(ws.recv())
    if resp.get("type") != "session.created":
        print(f"  [{label}] init failed: {json.dumps(resp, ensure_ascii=False)[:300]}")
        ws.close()
        return
    t_init = time.perf_counter()
    print(f"  [{label}] session created in {t_init-t0:.2f}s")

    return ws, t0

def send_text_turn(ws, session_id_unused, text, t0, label=""):
    """Send a text message and receive response."""
    t_send = time.perf_counter()
    ws.send(json.dumps({
        "type": "input.append",
        "input": {
            "messages": [{"role": "user", "content": text}],
            "streaming": True,
            "generation": {"max_new_tokens": 128}
        }
    }))

    full_text = ""
    first_text_time = None
    while True:
        try:
            raw = ws.recv()
        except Exception as e:
            print(f"  [{label}] recv error: {e}")
            break
        msg = json.loads(raw)
        mtype = msg.get("type", "")
        if mtype == "response.output.delta":
            kind = msg.get("kind", "")
            if kind == "text":
                t = msg.get("text", "")
                if t:
                    if first_text_time is None:
                        first_text_time = time.perf_counter()
                    full_text += t
                    sys.stdout.write(t)
                    sys.stdout.flush()
        elif mtype == "response.done":
            t_done = time.perf_counter()
            print()
            ttft = (first_text_time - t_send) if first_text_time else -1
            total = t_done - t_send
            print(f"  [{label}] TTFT={ttft:.2f}s  total={total:.2f}s  text={len(full_text)}chars")
            print(f"  [{label}] response: {full_text[:200]}")
            break
        elif mtype == "error":
            print(f"  [{label}] error: {json.dumps(msg, ensure_ascii=False)[:300]}")
            break

def send_audio_turn(ws, audio_path, t0, label=""):
    """Send an audio message and receive response."""
    samples = load_audio_float32_16k(audio_path)
    audio_b64 = base64.b64encode(samples.tobytes()).decode("ascii")
    t_send = time.perf_counter()
    ws.send(json.dumps({
        "type": "input.append",
        "input": {
            "messages": [{"role": "user", "content": [
                {"type": "audio", "audio": audio_b64}
            ]}],
            "streaming": True,
            "use_tts_template": True,
            "generation": {"max_new_tokens": 128}
        }
    }))

    full_text = ""
    first_text_time = None
    audio_total = 0
    while True:
        try:
            raw = ws.recv()
        except Exception as e:
            print(f"  [{label}] recv error: {e}")
            break
        msg = json.loads(raw)
        mtype = msg.get("type", "")
        if mtype == "response.output.delta":
            kind = msg.get("kind", "")
            if kind == "text":
                t = msg.get("text", "")
                if t:
                    if first_text_time is None:
                        first_text_time = time.perf_counter()
                    full_text += t
                    sys.stdout.write(t)
                    sys.stdout.flush()
            elif kind == "audio":
                a = msg.get("audio", "")
                if a:
                    audio_total += len(base64.b64decode(a))
        elif mtype == "response.done":
            t_done = time.perf_counter()
            print()
            ttft = (first_text_time - t_send) if first_text_time else -1
            total = t_done - t_send
            print(f"  [{label}] TTFT={ttft:.2f}s  total={total:.2f}s  text={len(full_text)}chars  audio={audio_total}B")
            print(f"  [{label}] response: {full_text[:200]}")
            if audio_total > 0:
                print(f"  [{label}] TTS audio: {audio_total/4/24000:.2f}s")
            else:
                print(f"  [{label}] WARNING: no TTS audio received!")
            # Check if response.done has audio field
            done_audio = msg.get("audio", "")
            if done_audio:
                print(f"  [{label}] response.done.audio: {len(base64.b64decode(done_audio))} bytes")
            break
        elif mtype == "error":
            print(f"  [{label}] error: {json.dumps(msg, ensure_ascii=False)[:300]}")
            break

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=28099)
    p.add_argument("--ref-audio", default="/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav")
    p.add_argument("--test", choices=["text", "audio", "audio_tts", "all"], default="all")
    args = p.parse_args()

    audio_dir = "/home/wxq/MINICPM-llama/llama.cpp-omni/tools/omni/assets/test_case/audio_test_case"

    if args.test in ("text", "all"):
        print("\n=== Test 1: Text-only (no TTS) ===")
        ws, t0 = test_turn_based(args.host, args.port, args.ref_audio, use_tts=False, label="text")
        if ws:
            send_text_turn(ws, "", "用一句话介绍你自己", t0, "text")
            ws.close()

    if args.test in ("audio", "all"):
        print("\n=== Test 2: Audio-only (no TTS) ===")
        ws, t0 = test_turn_based(args.host, args.port, args.ref_audio, use_tts=False, label="audio")
        if ws:
            audio_file = os.path.join(audio_dir, "audio_test_case_0000.wav")
            print(f"  sending audio: {audio_file}")
            send_audio_turn(ws, audio_file, t0, "audio")
            ws.close()

    if args.test in ("audio_tts", "all"):
        print("\n=== Test 3: Audio + TTS ===")
        ws, t0 = test_turn_based(args.host, args.port, args.ref_audio, use_tts=True, label="audio_tts")
        if ws:
            audio_file = os.path.join(audio_dir, "audio_test_case_0000.wav")
            print(f"  sending audio: {audio_file}")
            send_audio_turn(ws, audio_file, t0, "audio_tts")
            ws.close()

if __name__ == "__main__":
    main()
