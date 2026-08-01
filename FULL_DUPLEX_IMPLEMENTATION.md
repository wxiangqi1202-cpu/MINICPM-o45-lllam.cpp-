# MiniCPM-o 4.5 全双工推理实现文档 (Ascend 910B2 / llama.cpp-omni)

> 本文档记录在昇腾 910B2 NPU 上实现 MiniCPM-o 4.5 全双工推理的完整过程。
> 另一个 AI 可以直接按本文档启动项目。

---

## 1. 环境信息

| 项 | 值 |
|---|---|
| 硬件 | 华为昇腾 910B2 × 8 (64GB HBM/卡) |
| CANN | 9.1.0-beta.1 (Docker 容器内编译运行) |
| 宿主机 CANN | 8.3.RC1 (仅用于 npu-smi/驱动，不可运行编译产物) |
| 框架 | llama.cpp-omni (tc-mb/llama.cpp-omni, master 分支) |
| 模型 | MiniCPM-o 4.5 (Qwen3-8B backbone, 8.19B params, F16) |
| NPU 分配 | NPU 7: LLM+TTS+APM+VPM, NPU 0: T2W 声码器 |
| 并发 | -np 4, -c 32768 (每 slot 8192) |

### 1.1 模型文件

```
MiniCPM-o-4_5-gguf/
├── MiniCPM-o-4_5-F16.gguf           # LLM (16GB)
├── DFlash-Qwen3-8B-F16.gguf         # 推测解码 draft 模型 (4.2GB)
├── audio/MiniCPM-o-4_5-audio-F16.gguf  # APM (0.6GB)
├── vision/MiniCPM-o-4_5-vision-F16.gguf # VPM (1.1GB)
├── tts/
│   ├── MiniCPM-o-4_5-tts-F16.gguf       # TTS (1.1GB)
│   └── MiniCPM-o-4_5-projector-F16.gguf # 投影层 (15MB)
└── token2wav-gguf/                      # 声码器 (~870MB)
    ├── encoder.gguf, flow_matching.gguf, flow_extra.gguf
    ├── hifigan2.gguf, prompt_cache.gguf
```

### 1.2 编译

```bash
docker run -it --rm -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12

# 容器内
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/MINICPM-llama/llama.cpp-omni
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CANN=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined"
cmake --build build --config Release -j$(nproc) \
    --target llama-omni-server llama-bench specbench
```

---

## 2. 快速启动（3 个服务）

### 2.1 Backend (llama-omni-server)

```bash
docker run -d --name omni-spec --privileged \
  -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -p 28099:28099 \
  -w /workspace/MINICPM-llama/llama.cpp-omni \
  -e ASCEND_RT_VISIBLE_DEVICES=0,7 \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12 \
  bash -c "
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  export LD_LIBRARY_PATH=/workspace/MINICPM-llama/llama.cpp-omni/build/bin:\$LD_LIBRARY_PATH
  export GGML_CANN_WEIGHT_NZ=off
  export GGML_CANN_ACL_GRAPH=off
  export GGML_CANN_PREFILL_USE_GRAPH=on
  cd /workspace/MINICPM-llama/llama.cpp-omni
  /workspace/MINICPM-llama/llama.cpp-omni/build/bin/llama-omni-server \
    -m /workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf \
    -md /workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/DFlash-Qwen3-8B-F16.gguf \
    -ngl 99 -ngld 99 -fa 1 \
    --spec-draft-n-max 1 --spec-type draft-simple \
    --no-spec-draft-backend-sampling \
    --host 0.0.0.0 --port 28099 -c 32768 -np 4 --device CANN1
  "
```

### 2.2 Worker (官方 Demo 中转层)

```bash
docker run -d --name omni-worker --network host \
  -v /mnt/nvme1/wxq:/workspace \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12 \
  bash -c "
  pip install -q fastapi uvicorn httpx aiohttp websockets pydantic numpy 2>/dev/null
  cd /workspace/MINICPM-llama/demo
  PYTHONPATH=. python3 worker.py --host 0.0.0.0 --port 22401 --gpu-id 0 \
    --backend-server-url http://127.0.0.1:28099
  "
sleep 10
```

### 2.3 Gateway (官方 Demo Web UI)

```bash
# 启动脚本 /tmp/start_gw.sh 内容:
# cd /home/wxq/MINICPM-llama/demo
# export PYTHONPATH=.
# exec python3 gateway.py --host 0.0.0.0 --port 8008 --internal-port 8009 \
#   --https --ssl-certfile certs/cert.pem --ssl-keyfile certs/key.pem

setsid /tmp/start_gw.sh > /tmp/gw.log 2>&1 & disown
sleep 4

# 注册 worker
curl -s -X PUT http://localhost:8009/internal/workers/worker-0 \
  -H "Content-Type: application/json" \
  -d '{"endpoint":"localhost:22401","gpu_group":"0","labels":{}}'
```

### 2.4 验证

```bash
curl -s http://localhost:28099/health   # Backend
docker exec omni-worker python3 -c "import httpx;print(httpx.get('http://127.0.0.1:22401/health').json()['status'])"
curl -sk https://localhost:8008/health  # Gateway
```

### 2.5 Mac 访问

```bash
ssh -L 8008:localhost:8008 wxq@<服务器IP>
# 浏览器打开 https://localhost:8008/
```

---

## 3. 系统架构

```
Mac 浏览器 (HTTPS)
    ↓ :8008
Gateway (gateway.py) — 官方 Demo Web UI
    ↓ :22401
Worker (worker.py) — 中转层, aiohttp WS
    ↓ :28099
Backend (llama-omni-server)
├── NPU 7 (CANN1): LLM + DFlash + TTS + APM + VPM
└── NPU 0 (CANN0): T2W 声码器 (Flow Matching + HiFiGAN)
```

### 线程模型

| 线程 | NPU | 功能 |
|------|-----|------|
| WS Handler | — | 读取 WS 消息, 调度 prefill/decode, polling text_queue |
| Encoder | 7 | APM/VPM 编码音频/图像 |
| LLM (duplex_llm_thread) | 7 | 1:1 prefill+decode, 投机解码 |
| TTS (tts_thread_func_duplex) | 7 | LLM hidden states → audio tokens |
| T2W (t2w_thread_func_cpp) | 0 | audio tokens → 波形 (flow matching + HiFiGAN) |

---

## 4. 源码修改清单

### 4.1 全双工核心修复 (omni.cpp duplex_do_decode)

| 修复 | 说明 |
|------|------|
| `sample_with_hidden_and_token` 不自动 feed | 双工模式下,采样后不自动 feed token 到 KV cache,由调用方决定 feed 什么 |
| `<\|listen\|>` → `<\|tts_bos\|>` 替换 | 模型生成 `<\|listen\|>` 时,替换为 `<\|tts_bos\|>` 并 feed 到 KV (与 Python 对齐), 限制 3 次/帧 |
| `is_end_token(feed_token)` | 检查替换后的 token 而非原始 token, 防止替换后仍 break |
| `current_turn_ended` 每帧重置 | 每帧重置为 false, 允许 listen 替换触发 |
| NORMAL token 设 `current_turn_ended = false` | 与 Python 对齐: 任何非特殊 token 表示模型在说话 |
| Token 30 ('?') 拒绝 | 采样到 `?` (ID=30) 时替换为 `<\|listen\|>`, 防止重复循环 |
| `chunk_eos` + `</unit>` feed | chunk 末尾正确 feed `</unit>` (end token 已由 eval_id feed) |
| `text_queue` 过滤 ASCII `?` | 推送前过滤 0x3F 字符 (音频 token detokenize 为 `?`) |
| `llm_out->text` 过滤 `<\|tts_bos\|>` | 防止 TTS 输入包含特殊 token |
| LLM `penalty_repeat = 1.1` | 防止文本重复 (默认 1.0 无惩罚) |
| `max_audio_tokens = 6` (双工) | 减少 TTS 采样时间 (从 12 降到 6) |
| `step_size = 6` | 每 chunk 6 个 LLM token, 控制 TTS prefill 大小 |

### 4.2 WS Handler 修复 (ws_handler.cpp)

| 修复 | 说明 |
|------|------|
| text_queue 竞态修复 | `frag.empty() &&` 条件, 确保 `__IS_LISTEN__` 被处理后才 break |
| 全双工 TTS drain | response.done 前等 TTS/T2W 完成 |
| ASCII `?` (0x3F) 过滤 | `sanitize_utf8_stream` 中过滤音频 token 的 `?` 字符 |

### 4.3 T2W 声码器分卡 (token2wav-impl.cpp + omni.cpp)

| 修复 | 说明 |
|------|------|
| 4 处 backend CANN 支持 | `ggml_backend_cann_init(gpu_idx)` 替代仅 CUDA |
| Vocoder 设备策略 | CANN 构建下 vocoder 走 GPU 而非 CPU |
| T2W 线程 CANN device 0 | T2W 在 NPU 0 运行, 与 LLM(NPU 7) 分离 |
| `processing` 原子标志 | `T2WThreadInfo` 添加 processing 标志, drain 检测更精确 |
| `CHUNK_SIZE = 25` | T2W 滑动窗口主 chunk 大小 (模型设计值) |

### 4.4 Protocol 修复 (protocol.cpp)

| 修复 | 说明 |
|------|------|
| `ref_audio_base64` 顶层解析 | 同时检查 `voice` 子对象和顶层字段 |

### 4.5 Worker 修复 (worker.py + backend_client.py)

| 修复 | 说明 |
|------|------|
| `send_text(ensure_ascii=True)` | 所有 WS 发送使用 ASCII 编码, 避免 UTF-8 问题 |
| `aiohttp` 替代 `websockets` | backend_client.py 使用 aiohttp WS, 正确处理消息类型 |

### 4.6 前置修复 (之前已完成)

| 修复 | 文件 | 说明 |
|------|------|------|
| T2W 线程 aclrtSetDevice | omni.cpp | CANN per-thread 设备上下文 |
| omni_free 设备上下文 | omni.cpp | 服务退出不崩 |
| GGML_OP_SQR CANN 算子 | ggml-cann.cpp | 改用 `aclnn_mul(x,x)` |
| TTS 队列扩容 1→4 | omni.cpp | LLM 不阻塞 |

---

## 5. 性能数据

### 5.1 LLM 推理 (llama-bench / specbench)

| 测试 | TG 吞吐 | TPOT |
|------|---------|------|
| Baseline | 55.45 tok/s | 18.0ms |
| Spec Decode (DFlash n-max=1) | 76.4 tok/s | 13.1ms |

### 5.2 全双工 Stage Timing (chunks > 5)

| Stage | Mean | 说明 |
|-------|------|------|
| LLM decode | 114ms | NPU 7, 含投机解码 |
| LLM prefill | 18ms | NPU 7 |
| TTS interval | 997ms | NPU 7, 与 LLM 串行 |
| T2W inference | 296ms | NPU 0 |
| T2W RTF | 0.42 | 2.4x 实时 |
| T2W e2e | 801ms | 含队列等待 |
| Audio gap | 3.8s | **卡顿** (TTS 串行瓶颈) |

### 5.3 NPU 显存

| NPU | 用途 | HBM |
|-----|------|-----|
| 0 | T2W (encoder + flow_matching + HiFiGAN) | ~7 GB |
| 7 | LLM (F16 16GB) + DFlash (4.2GB) + TTS + APM + VPM | ~20 GB |

### 5.4 性能瓶颈分析

**卡顿根因**: TTS 模型在 NPU 7 上与 LLM 串行执行。每个 audio token 前向推理 83ms, 生成 6 个 token 需 ~500ms。加上 LLM decode (114ms) 和 T2W (296ms), 总管线 ~910ms per chunk, 而 audio 只有 ~0.5s → gap > duration → 卡顿。

**尝试过但失败的优化**: 将 TTS 移到 NPU 0 → segfault (CANN 设备隔离问题)。

---

## 6. 全双工协议 (WebSocket)

### 上行 (client → server)

```json
{"type": "session.init", "payload": {"mode": "full_duplex", "use_tts": true, "ref_audio_base64": "<base64 float32 PCM 16kHz>"}}
{"type": "input.append", "input": {"audio": "<base64 float32 PCM 16kHz>", "video_frames": ["<base64 JPEG>"]}}
```

### 下行 (server → client)

```json
{"type": "session.created", "session_id": "..."}
{"type": "response.output.delta", "kind": "text", "text": "你好"}
{"type": "response.output.delta", "kind": "audio", "audio": "<base64 float32 PCM 24kHz>"}
{"type": "response.output.delta", "kind": "listen"}
{"type": "response.done", "reason": "turn_end"}
```

---

## 7. 当前状态

### 已解决 ✓
- `??????` 乱码 (音频 token detokenize 为 `?`)
- text_queue 竞态 (LISTEN 事件丢失)
- TTS drain 缺失 (音频在 response.done 后到达)
- T2W 在 CPU 上运行 (RTF 1.2→0.42)
- 文本重复 (penalty 1.0→1.1)
- `is_end_token` 检查原始 token 而非替换后 token
- `sample_with_hidden_and_token` 自动 feed 导致 KV cache 污染
- 模型只 SPEAK 一轮 (listen 替换 + current_turn_ended 修复)
- 官方 Demo 连接 (worker.py + gateway.py)

### 已知问题 ⚠️
1. **语音卡顿**: TTS 与 LLM 共享 NPU 7 串行执行, gap=3.8s for 0.5s audio
2. **模型只 SPEAK 一轮后 LISTEN**: 非确定性行为, 取决于模型采样
3. **首次请求慢**: 模型懒加载, 首次 session.init 需 30-60s

### 优化方向
1. 将 TTS 模型移到独立 NPU (需解决 CANN 设备隔离)
2. 增大客户端音频缓冲 (前端 JS 改动)
3. 减少 TTS max_audio_tokens 或优化 TTS forward pass

---

## 8. 文件索引

### 项目结构

```
MINICPM-llama/
├── FULL_DUPLEX_IMPLEMENTATION.md   # 本文档
├── README.md                       # 部署文档
├── omni_web.html                   # 自研 Web UI (已弃用, 用官方 Demo)
├── serve_demo.py                   # 自研 HTTP 服务 (已弃用)
├── llama.cpp-omni/                 # 源码 + 编译产物
│   ├── tools/omni/omni.cpp         # 核心: 全双工逻辑
│   ├── tools/server/ws_handler.cpp # WS handler: drain + 竞态修复
│   ├── tools/server/protocol.cpp   # 协议解析
│   ├── tools/omni/token2wav/       # T2W 声码器
│   └── build/bin/llama-omni-server # 编译产物
├── MiniCPM-o-4_5-gguf/            # 模型文件
├── demo/                           # 官方 MiniCPM-o-Demo
│   ├── gateway.py                  # Gateway (Web UI)
│   ├── worker.py                   # Worker (中转层)
│   ├── runtime/backend_client.py   # Backend WS 客户端
│   └── static/                     # 前端文件
├── tests/                          # 测试脚本
└── minicpm_omni_benchmark/        # 性能 benchmark 脚本
```

### 关键修改文件

| 文件 | 修改内容 |
|------|---------|
| `tools/omni/omni.cpp` | 双工核心: 采样不自动 feed, listen 替换, is_end_token(feed_token), penalty, max_audio_tokens, step_size, text_queue 过滤, T2W 分卡 |
| `tools/server/ws_handler.cpp` | TTS drain, text_queue 竞态, ASCII ? 过滤 |
| `tools/omni/omni.h` | T2WThreadInfo processing 标志 |
| `tools/omni/token2wav/token2wav-impl.cpp` | 4 处 CANN backend 支持 |
| `tools/server/protocol.cpp` | ref_audio 顶层解析 |
| `demo/worker.py` | ensure_ascii=True |
| `demo/runtime/backend_client.py` | aiohttp 替代 websockets |

---

## 9. 更新日志

- **2026-07-30 v1**: 全双工基础实现, text_queue 竞态修复, TTS drain, T2W 分卡 NPU 0
- **2026-07-30 v2**: CHUNK_SIZE 10→25, 卡顿改善
- **2026-07-30 v3**: 投机解码开启, stage timing 分析
- **2026-07-30 v4**: `?` 乱码修复 (ASCII 0x3F 过滤)
- **2026-07-31 v5**: listen→tts_bos 替换, token 30 拒绝, current_turn_ended 修复
- **2026-07-31 v6**: `sample_with_hidden_and_token` 拆分 (不自动 feed), `is_end_token(feed_token)`, penalty 1.1, max_audio_tokens=6, 官方 Demo 连接
- **2026-07-31 v7**: TTS profiling, 确认瓶颈为 TTS+LLM 共享 NPU 7 串行
