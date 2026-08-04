# MiniCPM-o 4.5 · llama.cpp-omni 部署文档 (Ascend 910B2)

## 环境信息

| 项 | 值 |
|---|---|
| 硬件 | 华为昇腾 910B2 × 8 (64GB HBM/卡) |
| CANN | 9.1.0-beta.1 (Docker 容器内) |
| 框架 | llama.cpp-omni (tc-mb/llama.cpp-omni, master 分支) |
| 模型 | MiniCPM-o 4.5 (Qwen3-8B backbone, 8.19B params) |
| 编译 | CANN 后端, OpenSSL OFF, `--allow-shlib-undefined` |
| NPU 分配 | CANN1(NPU 7) = LLM + TTS, CANN0(NPU 0) = VPM + T2W |

## 目录结构

```
MINICPM-llama/
├── llama.cpp-omni/          # 源码 + 编译产物
│   └── build/bin/            # llama-bench, llama-omni-server, specbench 等
├── MiniCPM-o-4_5-gguf/      # GGUF 模型 (仅保留 F16)
│   ├── MiniCPM-o-4_5-F16.gguf       # LLM (16GB)
│   ├── DFlash-Qwen3-8B-F16.gguf     # Draft 模型 (4.2GB)
│   ├── vision/                       # 视觉编码器 (1.1GB)
│   ├── audio/                        # 音频编码器 (0.6GB)
│   ├── tts/                          # TTS + Projector (1.1GB + 15MB)
│   └── token2wav-gguf/              # 声码器 (870MB)
├── demo/                    # 前端 + Gateway
│   ├── gateway.py            # HTTPS 网关 (端口 8008)
│   ├── static/omni/          # 视频双工前端
│   └── certs/                # 自签名 SSL 证书
└── README.md                 # 本文件
```

## 快速启动（完整复现步骤）

### 1. 启动推理容器

```bash
docker run -d --name omni-spec --privileged \
  -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -p 28099:28099 \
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

### 2. 启动 Gateway（宿主机）

```bash
cd /mnt/nvme1/wxq/MINICPM-llama/demo
nohup python3 gateway.py \
  --host 0.0.0.0 --port 8008 --internal-port 8009 \
  --https --ssl-certfile certs/cert.pem --ssl-keyfile certs/key.pem \
  > /tmp/gateway.log 2>&1 &
```

### 3. 注册 Worker

```bash
curl -X PUT http://localhost:8009/internal/workers/omni-spec \
  -H "Content-Type: application/json" \
  -d '{"endpoint": "localhost:28099", "gpu_group": "npu", "labels": {"type": "omni"}}'
```

### 4. 访问前端

- 视频双工：`https://<server-ip>:8008/omni`
- 音频双工：`https://<server-ip>:8008/audio_duplex`
- 单工对话：`https://<server-ip>:8008/half_duplex`

（自签名证书，浏览器点"高级"→"继续前往"）

## 全双工关键参数（对齐 Realtime API DuplexConfig）

| 参数 | 值 | 说明 |
|------|-----|------|
| temperature | 0.7 | 让模型能自主产生 turn_eos 停止说话 |
| top_k | 20 | 采样范围 |
| top_p | 0.8 | 核采样 |
| repetition_penalty | 1.05 | 防重复 (window=512) |
| max_new_speak_tokens_per_chunk | 20 | 每帧最多 20 个 text token |
| 文本长度限制 | 28 字符 | 超过强制 chunk_eos |
| force_listen_count | 3 | 开头 3 帧强制 listen |
| vision 帧率 | 每 3 帧 1 次 | 平衡音视频 token 比例 |
| max_slice_nums (duplex) | 0 | 仅 overview，64 tokens/帧 |
| 滑动窗口 high_water | 800 tokens | 超过触发清理 |
| 滑动窗口 low_water | 600 tokens | 清理目标 |

## 性能数据（2026-08-04 实测）

### 全链路 RTF

| 阶段 | 耗时 | 设备 | 说明 |
|------|------|------|------|
| VPM（视觉编码） | ~200 ms/帧 | NPU 0 | 每 3 帧 1 次 |
| APM（音频编码） | ~20 ms/帧 | CPU | Whisper encoder |
| LLM prefill (fused) | ~20-50 ms/帧 | NPU 7 | 77 tokens (vision) 或 11 tokens (audio) |
| LLM decode | ~20-50 ms/帧 | NPU 7 | 最多 20 text tokens |
| TTS (audio tokens) | ~260 ms/chunk | NPU 7 | 26 tokens, ~10ms/token |
| T2W (vocoder) | ~270 ms/chunk | NPU 0 | **RTF = 0.27** |
| **全链路** | **~630 ms** | — | **RTF ≈ 0.63（实时可行）** |

### 纯文本推理性能

| 指标 | Baseline | Spec Decode | 提升 |
|------|---------|-------------|------|
| TG 吞吐 | 56.6 tok/s | **76.0 tok/s** | +34% |
| TPOT | 17.7 ms | **13.2 ms** | -25% |
| PP128 吞吐 | 3,946 tok/s | — | — |
| 显存 | 16 GB | 20.2 GB | +4.2GB (draft) |

## 全双工状态机（对齐 Python 参考实现）

### Duplex decode 循环（每帧 1 次）

```
for j in range(max_new_speak_tokens_per_chunk=20):
    sample token
    
    if token == listen AND NOT current_turn_ended:
        replace with tts_bos  (强制继续说话)
    
    if token in [listen, chunk_eos, chunk_tts_eos]:
        break  (终止本帧)
    
    feed token to KV cache
    
    if token is normal text:
        current_turn_ended = False
        if len(text) >= 28: force chunk_eos; break
    
    if token == turn_eos:
        current_turn_ended = True

after loop: feed </unit>, push TTS, sliding_window_enforce
```

### current_turn_ended 状态转换

```
初始值: True（模型默认等待用户说话）
模型输出 speak/text token → False（listen 被替换，让模型继续说）
模型输出 turn_eos → True（listen 不再被替换，模型可以停）
跨帧持久化：不在每帧重置
```

## 源码修复汇总

### 视频全双工修复 (0a6e2ac)

| 修复 | 说明 |
|------|------|
| max_slice_nums=0 | duplex encoder 强制只 overview (64 tokens/帧) |
| vision 帧率降采样 | 每 3 帧注入 1 次 vision |
| WebSocket 路由 | 添加 /v1/worker/duplex 和 /v1/worker/chat |
| Gateway ping_timeout | 60s 覆盖模型加载时间 |

### 协议对齐修复 (43b6a20)

| 修复 | 说明 |
|------|------|
| 采样参数 | temperature=0.7, top_k=20, top_p=0.8 |
| 单层循环 | max_new_speak_tokens=20, j 无条件递增 |
| 28 字符限制 | 文本超长强制 chunk_eos |
| 滑动窗口 | basic 模式, high=800/low=600 |
| session.close | 回复 session.closed |
| mode_override | /v1/worker/chat 强制 turn_based |

### CANN 底层修复

| 修复 | 文件 | 效果 |
|------|------|------|
| T2W 线程 aclrtSetDevice | omni.cpp | TTS 声码器不再崩溃 |
| GGML_OP_SQR 算子 | ggml-cann.cpp | Token2Wav SQR 不再断言失败 |
| ACL graph 捕获 memcpy | ggml-cann.cpp | 捕获期间不 set_tensor |

## 已知限制

1. **模型退化**：KV cache 过长（>800 tokens）时模型可能生成重复字符（如 `///`），滑动窗口缓解但不完全消除
2. **自问自答**：listen→tts_bos 替换机制让模型在 current_turn_ended=False 时不能停，说完后可能自己提问。temperature=0.7 缓解
3. **Gateway worker 卡住**：前端异常断开后 gateway 可能不释放 worker，重启 gateway 可恢复
4. **首次连接慢**：模型加载需 ~12 秒（warmup 可解决但需额外 commit）
5. **CANN 不支持 embedding output**：推测解码只能 n-max=1

## 编译说明

```bash
# 在 CANN 9.1 容器内
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/MINICPM-llama/llama.cpp-omni

cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CANN=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined"

cmake --build build --config Release -j$(nproc) \
    --target llama-omni-server llama-bench specbench
```

## Git 历史

```
43b6a20 fix: 对齐 Realtime API 协议 + 单工兼容 + 滑动窗口
0a6e2ac fix: 视频全双工推理修复
a22ac4a fix: 对齐 Python 参考实现的 turn_eos 处理逻辑
837c352 tune: force_listen=1, listen_replace_count=1, TTS n_ctx=4096, buffer=400ms
f8ca111 fix: ACL graph 捕获期间 memcpy 崩溃 + TTS 归位 NPU7 + 前端缓冲 800ms
181f45b perf: move head_code matmul to NPU + TTS to NPU0
68fa504 improve: audio duplex stability and turn management
60556bf working state: audio duplex functional
```
