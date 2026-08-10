#!/usr/bin/env python3

import argparse
import base64
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from math import gcd
from pathlib import Path

import cv2
import numpy as np
import websocket
from scipy.io import wavfile
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QA = ROOT / "benchmark_data/Daily-Omni-official/qa.json"
DEFAULT_MEDIA = ROOT / "benchmark_data/Daily-Omni/Videos"
DEFAULT_RESULTS = ROOT / "benchmark_data/Daily-Omni/results"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Daily-Omni through llama-omni-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28099)
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA)
    parser.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA)
    parser.add_argument("--mode", choices=["audio", "av"], default="av")
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--duration", choices=["30s", "60s"])
    parser.add_argument("--max-video-frames", type=int, default=128)
    parser.add_argument("--max-slice-nums", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    parser.add_argument("--max-items", type=int, default=0, help="0 runs all matching items")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--connect-timeout", type=float, default=60)
    parser.add_argument("--response-timeout", type=float, default=300)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_audio(path):
    sample_rate, samples = wavfile.read(path)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        scale = float(max(abs(info.min), info.max))
        samples = samples.astype(np.float32) / scale
    else:
        samples = samples.astype(np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sample_rate != 16000:
        divisor = gcd(sample_rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, sample_rate // divisor)
    return np.ascontiguousarray(samples, dtype=np.float32)


def load_media_chunks(video_path, audio_path, mode, max_frames, duration_seconds):
    audio = load_audio(audio_path)
    chunk_count = min(max_frames, duration_seconds)
    capture = None
    total_frames = 0
    if mode == "av":
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise RuntimeError(f"Invalid video FPS: {video_path}")
    chunks = []
    try:
        for index in range(chunk_count):
            start = index * 16000
            segment = audio[start:start + 16000]
            if len(segment) < 16000:
                segment = np.pad(segment, (0, 16000 - len(segment)))
            chunk = {"audio": base64.b64encode(segment.astype(np.float32).tobytes()).decode("ascii")}
            if capture is not None:
                frame_index = min(total_frames - 1, int((index + 0.5) * fps))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read frame {frame_index} from {video_path}")
                encoded, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not encoded:
                    raise RuntimeError(f"Cannot encode frame {frame_index} from {video_path}")
                chunk["image"] = base64.b64encode(buffer).decode("ascii")
            chunks.append(chunk)
    finally:
        if capture is not None:
            capture.release()
    return chunks, len(audio) / 16000


def build_prompt(item, mode):
    choices = item["Choice"]
    media_desc = "given video and audio together" if mode == "av" else "given audio"
    return (
        "Your task is to accurately answer multiple-choice questions "
        f"based on the {media_desc}.\n"
        "Select the single most accurate answer from the given choices.\n"
        f"Question: {item['Question']}\n"
        f"Choices: {choices}\n"
        "Your answer should be a capital letter representing your choice: "
        "A, B, C, or D. Don't generate any other text.\n"
    )


def extract_choice(text):
    stripped = text.strip().upper()
    if stripped[:1] in {"A", "B", "C", "D"}:
        return stripped[0]
    match = re.search(r"\b([ABCD])\b", stripped)
    return match.group(1) if match else None


def receive_answer(ws):
    text_parts = []
    first_text_time = None
    while True:
        message = json.loads(ws.recv())
        message_type = message.get("type")
        if message_type == "response.output.delta" and message.get("kind") == "text":
            text = message.get("text", "")
            if text:
                first_text_time = first_text_time or time.perf_counter()
                text_parts.append(text)
        elif message_type == "response.done":
            if not text_parts and message.get("text"):
                first_text_time = first_text_time or time.perf_counter()
                text_parts.append(message["text"])
            return "".join(text_parts), first_text_time, message
        elif message_type == "error":
            raise RuntimeError(json.dumps(message, ensure_ascii=False))


def evaluate_item(args, item):
    video_id = item["video_id"]
    audio_path = args.media_dir / video_id / f"{video_id}_audio.wav"
    video_path = args.media_dir / video_id / f"{video_id}_video.mp4"
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)
    if args.mode == "av" and not video_path.exists():
        raise FileNotFoundError(video_path)
    duration_seconds = int(item["video_duration"].removesuffix("s"))
    media_chunks, audio_seconds = load_media_chunks(
        video_path, audio_path, args.mode, args.max_video_frames, duration_seconds
    )
    ws = websocket.WebSocket()
    try:
        ws.connect(f"ws://{args.host}:{args.port}/backend", timeout=args.connect_timeout)
        ws.settimeout(args.response_timeout)
        init_started = time.perf_counter()
        ws.send(json.dumps({
            "type": "session.init",
            "payload": {
                "mode": "turn_based",
                "use_tts": False,
                "config": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "seed": args.seed,
                    "penalty_repeat": 1.0,
                    "penalty_last_n": 0,
                    "length_penalty": 1.0,
                },
            },
        }))
        init_message = json.loads(ws.recv())
        if init_message.get("type") != "session.created":
            raise RuntimeError(f"session.init failed: {init_message}")
        request_started = time.perf_counter()
        ws.send(json.dumps({
            "type": "input.append",
            "input": {
                "messages": [
                    {"role": "system", "content": args.system_prompt},
                    {"role": "user", "content": build_prompt(item, args.mode)},
                ],
                "media_chunks": media_chunks,
                "max_slice_nums": args.max_slice_nums,
                "streaming": True,
                "generation": {"max_new_tokens": 10, "length_penalty": 1.0},
            },
        }))
        response, first_text_time, done_message = receive_answer(ws)
        finished = time.perf_counter()
        prediction = extract_choice(response)
        return {
            "status": "ok",
            "prediction": prediction,
            "response": response,
            "correct": prediction == item["Answer"].strip().upper(),
            "init_seconds": request_started - init_started,
            "ttft_seconds": first_text_time - request_started if first_text_time else None,
            "total_seconds": finished - request_started,
            "audio_seconds": audio_seconds,
            "media_chunks": len(media_chunks),
            "video_frames": len(media_chunks) if args.mode == "av" else 0,
            "server_metrics": done_message.get("metrics", {}),
        }
    finally:
        ws.close()


def select_items(args):
    items = json.loads(args.qa.read_text(encoding="utf-8"))
    if args.video_id:
        selected_ids = set(args.video_id)
        items = [item for item in items if item["video_id"] in selected_ids]
    if args.duration:
        items = [item for item in items if item["video_duration"] == args.duration]
    items = items[args.offset:]
    if args.max_items:
        items = items[:args.max_items]
    return items


def print_summary(results):
    successful = [result for result in results if result["status"] == "ok"]
    correct = sum(result["correct"] for result in successful)
    overall_accuracy = correct / len(results) if results else 0.0
    successful_accuracy = correct / len(successful) if successful else 0.0
    coverage = len(successful) / len(results) if results else 0.0
    print(
        f"\nProcessed={len(results)} successful={len(successful)} coverage={coverage:.2%} "
        f"correct={correct} overall_accuracy={overall_accuracy:.2%} "
        f"successful_accuracy={successful_accuracy:.2%}"
    )
    grouped = defaultdict(list)
    for result in successful:
        grouped[result["Type"]].append(result)
    for qa_type in sorted(grouped):
        group = grouped[qa_type]
        group_correct = sum(result["correct"] for result in group)
        print(f"  {qa_type}: {group_correct}/{len(group)} = {group_correct / len(group):.2%}")
    predictions = Counter(result["prediction"] for result in successful)
    print(f"Predictions={dict(predictions)}")


def main():
    args = parse_args()
    items = select_items(args)
    if not items:
        raise SystemExit("No matching QA items")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or DEFAULT_RESULTS / f"daily_omni_{args.mode}_{timestamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with output.open("w", encoding="utf-8") as result_file:
        for index, item in enumerate(items, 1):
            base = {key: item.get(key) for key in ("video_id", "Question", "Choice", "Answer", "Type", "video_category", "video_duration")}
            try:
                measured = evaluate_item(args, item)
            except Exception as exc:
                measured = {"status": "error", "error": str(exc), "correct": False}
            result = {**base, **measured}
            results.append(result)
            result_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            result_file.flush()
            print(f"[{index}/{len(items)}] {result['video_id']} gold={result['Answer']} pred={result.get('prediction')} status={result['status']} correct={result['correct']}")
    print_summary(results)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
