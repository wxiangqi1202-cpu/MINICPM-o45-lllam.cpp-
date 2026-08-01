#!/usr/bin/env python3
"""
MiniCPM-o 4.5 全双工效果测试 v2 (websocket-client, float32 PCM)
================================================================
按部署文档 §6/§7 与 ws_handler.cpp 源码实现:
- 用 websocket-client (同步, 无 keepalive ping), 避免模型加载期 ping 超时断连 (§7.2)
- 音频为 float32 PCM (16kHz mono) base64, 而非 int16 (write_audio_wav 解码为 float32)
- use_tts 显式 false (默认 true, 会触发 vocoder 线程 CANN 崩溃)
- 单 session, 发送线程流式喂 1s/帧, 主线程接收 text/listen delta

用法:
  python3 duplex_test_v2.py --audio /path/to/sunwukong.wav --out /tmp/duplex_out.wav
"""
import argparse
import base64
import json
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

import websocket  # websocket-client


def load_audio_float32_16k(path: str) -> np.ndarray:
    """读取 wav -> 16kHz mono float32 (值域任意, 服务端按 float32 原样写 wav)."""
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000)
        up, down = 16000 // g, sr // g
        data = resample_poly(data, up, down).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=28099)
    p.add_argument("--audio", required=True)
    p.add_argument("--out", default="/tmp/duplex_out.txt")
    p.add_argument("--chunk-sec", type=float, default=1.0)
    p.add_argument("--use-tts", action="store_true")
    args = p.parse_args()

    samples = load_audio_float32_16k(args.audio)
    sr = 16000
    chunk_n = int(sr * args.chunk_sec)
    total_dur = len(samples) / sr
    frames = [samples[i:i + chunk_n] for i in range(0, len(samples), chunk_n)]
    print(f"  输入: {args.audio}")
    print(f"  时长 {total_dur:.2f}s @16kHz float32, 帧数 {len(frames)} (每帧 {args.chunk_sec}s)")

    url = f"ws://{args.host}:{args.port}/backend"
    ws = websocket.WebSocket()
    ws.connect(url, timeout=60)          # 同步, 无自动 ping
    ws.settimeout(300)                   # 模型加载可能 30-60s
    print(f"  已连接: {url}")

    t0 = time.perf_counter()

    # 1) session.init
    ws.send(json.dumps({
        "type": "session.init",
        "payload": {"mode": "full_duplex", "use_tts": args.use_tts}
    }))
    init_resp = json.loads(ws.recv())
    print(f"  [{time.perf_counter()-t0:.2f}s] {init_resp.get('type')}")
    if init_resp.get("type") != "session.created":
        print(f"  初始化失败: {json.dumps(init_resp, ensure_ascii=False)[:300]}")
        ws.close()
        sys.exit(1)
    t_session = time.perf_counter()
    print(f"  会话建立耗时: {t_session - t0:.2f}s")

    stop_send = threading.Event()
    first_text_time = None
    first_audio_time = None
    text_acc = []
    audio_chunks = bytearray()
    listen_count = 0

    def sender():
        for i, frame in enumerate(frames):
            if stop_send.is_set():
                return
            if len(frame) == 0:
                continue
            audio_b64 = base64.b64encode(frame.tobytes()).decode("ascii")
            try:
                ws.send(json.dumps({
                    "type": "input.append",
                    "input": {"audio": audio_b64}
                }))
            except Exception as e:
                print(f"\n  [发送异常] {e}")
                return
            time.sleep(args.chunk_sec)
        print(f"\n  [音频流发送完毕, 等待应答...]")

    th = threading.Thread(target=sender, daemon=True)
    t_stream = time.perf_counter()
    th.start()

    # 2) 接收循环
    while True:
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            print(f"\n  [接收超时]")
            break
        except Exception as e:
            print(f"\n  [连接结束] {e}")
            break
        if not raw:
            break
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        mtype = msg.get("type", "")
        if mtype == "response.output.delta":
            kind = msg.get("kind", "")
            if kind == "text":
                t = msg.get("text", "")
                if t:
                    if first_text_time is None:
                        first_text_time = time.perf_counter()
                    text_acc.append(t)
                    sys.stdout.write(t)
                    sys.stdout.flush()
            elif kind == "listen":
                listen_count += 1
                print(f"\n  [listen] 模型转入倾听 (第{listen_count}次)")
            elif kind == "audio":
                a = msg.get("audio", "")
                if a:
                    if first_audio_time is None:
                        first_audio_time = time.perf_counter()
                    audio_chunks.extend(base64.b64decode(a))
        elif mtype == "response.done":
            print(f"\n  [response.done] reason={msg.get('reason')}")
            break
        elif mtype == "error":
            print(f"\n  [error] {json.dumps(msg, ensure_ascii=False)[:300]}")
            break
        elif mtype == "session.closed":
            print(f"\n  [session.closed]")
            break

    stop_send.set()
    th.join(timeout=2)
    t_end = time.perf_counter()
    try:
        ws.close()
    except Exception:
        pass

    full_text = "".join(text_acc)
    print()
    print(f"  {'='*50}")
    print(f"  回复文本 ({len(full_text)} 字符): {full_text[:400]}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"  文本已保存: {out}")
    print(f"  listen 事件: {listen_count}")
    if first_text_time:
        print(f"  首文本延迟 (流式开始->首个文本): {first_text_time - t_stream:.2f}s")
    if first_audio_time:
        print(f"  首音频延迟 (流式开始->首个TTS音频): {first_audio_time - t_stream:.2f}s")
    print(f"  TTS 音频: {len(audio_chunks)} bytes ({len(audio_chunks)/2/24000:.2f}s @24kHz)")
    if audio_chunks:
        import wave as _wave
        wav_out = out.with_suffix(".wav")
        with _wave.open(str(wav_out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(bytes(audio_chunks))
        print(f"  TTS 音频已保存: {wav_out}")
    print(f"  总耗时: {t_end - t0:.2f}s (会话建立 {t_session-t0:.2f}s + 流式 {t_end-t_session:.2f}s)")


if __name__ == "__main__":
    main()
