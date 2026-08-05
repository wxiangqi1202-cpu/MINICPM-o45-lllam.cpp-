# MiniCPM-o 4.5 全双工推理实现文档 (Ascend 910B2 / llama.cpp-omni)

> 本文档记录在昇腾 910B2 NPU 上实现 MiniCPM-o 4.5 全双工推理的完整过程及性能优化记录。

---

## 1. 环境信息

| 项 | 值 |
|---|---|
| 硬件 | 华为昇腾 910B2 × 8 (64GB HBM/卡) |
| CANN | 9.1.0-beta.1 (Docker 容器内编译运行) |
| 框架 | llama.cpp-omni (tc-mb/llama.cpp-omni, master 分支) |
| 模型 | MiniCPM-o 4.5 (Qwen3-8B backbone, 8.19B params, F16) |
| NPU 分配 | NPU 7 (CANN1): LLM + TTS, NPU 0 (CANN0): VPM + APM + T2W |
| n_ctx | 8192 |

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

---

## 2. 快速启动

### 2.1 Backend (llama-omni-server)

```bash
docker run -d --name omni-spec --privileged \
  -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -e ASCEND_RT_VISIBLE_DEVICES=0,7 \
  -p 28099:28099 \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12 \
  bash -c "
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/cann-9.1.0-beta.1/share/info/ascendnpu-ir/bin/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh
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
      --host 0.0.0.0 --port 28099 -c 8192 -np 4 --device CANN1
  "
```

### 2.2 Gateway

```bash
cd /mnt/nvme1/wxq/MINICPM-llama/demo
nohup python3 gateway.py \
  --host 0.0.0.0 --port 8008 --internal-port 8009 \
  --https --ssl-certfile certs/cert.pem --ssl-keyfile certs/key.pem \
  > /tmp/gateway.log 2>&1 &
```

### 2.3 注册 Worker

```bash
curl -X PUT http://localhost:8009/internal/workers/omni-spec \
  -H "Content-Type: application/json" \
  -d '{"endpoint": "localhost:28099", "gpu_group": "npu", "labels": {"type": "omni"}}'
```

---

## 3. 系统架构

```
浏览器 (HTTPS)
    ↓ :8008
Gateway (gateway.py)
    ↓ :28099
Backend (llama-omni-server)
├── NPU 7 (CANN1): LLM + DFlash + TTS
└── NPU 0 (CANN0): VPM + APM + T2W 声码器
```

### 线程模型

| 线程 | NPU | 功能 |
|------|-----|------|
| WS Handler | — | 读取 WS 消息, 调度 prefill/decode, polling text_queue |
| Encoder | 0 | VPM/APM 编码（CANN graph replay） |
| LLM (duplex_llm_thread) | 7 | 1:1 prefill+decode, 投机解码 |
| TTS (tts_thread_func_duplex) | 7 | LLM hidden states → audio tokens（ACL Graph replay） |
| T2W (t2w_thread_func_cpp) | 0 | audio tokens → 波形（ACL Graph replay） |

---

## 4. 全双工状态机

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

---

## 5. 性能数据（2026-08-05，commit 7ba48eb）

### 5.1 SPEAK 生成阶段各阶段耗时（热启动）

| 阶段 | 耗时 | 设备 | 说明 |
|------|------|------|------|
| VPM graph_compute | 43ms | NPU 0 | CANN graph replay，每 3 帧 1 次 |
| APM | 19ms | NPU 0 | Whisper encoder |
| LLM prefill (fused) | 19ms | NPU 7 | 11 tokens |
| LLM decode | 88ms | NPU 7 | 3 tokens × 19ms eval + 20ms overhead |
| TTS audio_gen | 102ms | NPU 7 | 26 tokens × 3.9ms，ACL Graph replay |
| T2M compute | 111ms | NPU 0 | 5×16 DiT blocks，ACL Graph replay |
| VOC compute | 117ms | NPU 0 | HiFi-GAN-2，scale_bias NPU 原生 |
| **T2W 总计** | **238ms** | NPU 0 | T2M + VOC + overhead |

### 5.2 SPEAK RTF

| 指标 | 值 |
|------|-----|
| T2W RTF (median) | 0.24 |
| T2W RTF (min) | 0.23 |
| SPEAK RTF (pipeline 稳态) | 0.24 |
| SPEAK RTF (首响串行) | 0.45 |

### 5.3 纯文本推理

| 指标 | Baseline | Spec Decode |
|------|---------|-------------|
| TG 吞吐 | 56.6 tok/s | 76.0 tok/s |
| TPOT | 17.7 ms | 13.2 ms |

### 5.4 NPU 显存

| NPU | 用途 | HBM |
|-----|------|-----|
| 0 | VPM + APM + T2W (encoder + flow_matching + HiFiGAN) | ~7 GB |
| 7 | LLM (F16 16GB) + DFlash (4.2GB) + TTS | ~20 GB |

---

## 6. 性能优化记录

### 6.1 VPM 优化（232ms → 43ms，-82%）

| 优化 | Commit | 效果 | 文件 |
|------|--------|------|------|
| Flash Attention 替换手动 attention | d0a6873 | 232ms → 203ms | vision.cpp |
| CANN ACL Graph 启用 | a4653aa | 203ms → 134ms | omni.cpp |
| ACL Graph 仅对 VPM 启用 | ec674b9 | 修复 LLM/TTS 崩溃 | omni.cpp |

**关键技术**：
- VPM 的 `build_attn` 函数中，将手动 `mul_mat→soft_max→mul_mat` 替换为 `ggml_flash_attn_ext`
- head_dim=72 自动 pad 到 80（`GGML_PAD(72, 16)`）
- bidirectional attention（preTokens=nextTokens=65535）
- VPM 在 `omni_init` 中临时 setenv `GGML_CANN_ACL_GRAPH=on`，初始化后恢复

### 6.2 TTS 优化（310ms → 102ms，-67%）

| 优化 | Commit | 效果 | 文件 |
|------|--------|------|------|
| ACL Graph 启用（双工模式） | b50cabc | 250ms → 102ms | omni.cpp, ggml-cann.cpp |
| 双工/单工模式分离 | f470f07 | 单工不崩溃 | omni.cpp |

**关键技术**：
- TTS 使用 `batch.embd`（embedding 输入），ACL Graph capture 期间需要同步 memcpy
- 双工模式下 TTS 只做 single-token decode（graph 结构固定），启用 ACL Graph
- 单工模式有 prefill（多 token），ACL Graph capture 会导致同步 memcpy 崩溃，保持关闭

### 6.3 T2W 优化（272ms → 238ms，-13%）

| 优化 | Commit | 效果 | 文件 |
|------|--------|------|------|
| 常量持久化 + 去冗余 sync + 去 cache export | f2c1063 | 272ms → 261ms | token2wav-impl.cpp |
| scale_bias(bias≠0) NPU 原生支持 | ad6d500 | VOC 114ms → 103ms | aclnn_ops.cpp, ggml-cann.cpp |
| T2W ACL Graph 启用 | 7ba48eb | T2M 148ms → 111ms | omni.cpp |

**关键技术**：
- `ggml_scale_bias(bias≠0)` 原本不被 CANN 支持，导致 Snake activation（54 次/推理）CPU fallback
- 修改 `ggml_cann_scale`：bias≠0 时用 `Muls + Adds` 两步实现
- T2W 在 CANN0 上独占运行，启用 ACL Graph 不与 TTS/LLM 冲突
- STFT/sine 常量只在首次上传
- T2M 冗余 sync 和 cache export 已去除

### 6.4 LLM 配置

| 配置 | 说明 |
|------|------|
| Flash Attention 开启 | -fa 1，18ms/token |
| ACL Graph 关闭 | 与 TTS 共享 CANN1，设备级 capture 冲突 |
| 滑窗 high=700/low=300 | F16 softmax 在 n_past>770 时精度退化 |

### 6.5 F16 精度退化问题

**问题**：CANN `FusedInferAttentionScoreV2` 全程 F16 计算（包括 softmax），n_past > ~770 时 softmax 精度不足导致模型输出退化为 `///`。

**根因分析**：
- F16 有效范围 [-65504, 65504]，mantissa 10 位
- 770+ 个元素的 softmax 在 F16 中 exp 溢出 + 求和精度丢失
- 退化后即使滑窗裁剪也无法恢复（`///` token 仍在最近 KV cache 中）

**尝试过的方案**：
1. 禁用 LLM Flash Attention（手动 attention 的 softmax 在 F32 计算）→ 有效但性能降 25%，ACL Graph 无法启用，已回退
2. LLM ACL Graph + warmup capture → CANN1 设备级 capture 与 TTS 冲突，已回退
3. 滑窗 high=700/low=300 → 在退化阈值前裁剪，当前方案

**长期方案**：修改 CANN 后端用 BF16 或 F32 计算 attention softmax

---

## 7. 源码修改清单

### 7.1 全双工核心 (omni.cpp)

| 修改 | 说明 |
|------|------|
| `sample_with_hidden_and_token` 不自动 feed | 双工模式下由调用方决定 feed |
| `<\|listen\|>` → `<\|tts_bos\|>` 替换 | 对齐 Python，current_turn_ended 控制 |
| `is_end_token(feed_token)` | 检查替换后的 token |
| `current_turn_ended` 跨帧持久化 | 初始 True，speak 时 False，turn_eos 时 True |
| VPM ACL Graph 临时开启 | `omni_init` 中 setenv，初始化后恢复 |
| TTS ACL Graph 双工模式开启 | 双工 on / 单工 off |
| T2W ACL Graph 开启 | `omni_init` 中 setenv |
| `penalty_repeat = 1.05` | 防重复 (window=512) |
| `max_audio_tokens = 26` (双工) | 26 tokens/chunk |

### 7.2 VPM (vision.cpp)

| 修改 | 说明 |
|------|------|
| Flash Attention 替换手动 attention | `ggml_flash_attn_ext`，head_dim=72 auto-pad |
| VPM graph 计时 | `[VPM_GRAPH_PROF]` 日志 |

### 7.3 CANN 后端 (ggml-cann.cpp, aclnn_ops.cpp)

| 修改 | 说明 |
|------|------|
| `ggml_scale_bias(bias≠0)` 支持 | Muls + Adds，消除 Snake activation CPU fallback |
| `supports_op` SCALE 返回 true | 不再 CPU fallback |

### 7.4 T2W (token2wav-impl.cpp)

| 修改 | 说明 |
|------|------|
| STFT/sine 常量持久化 | 只首次上传 |
| T2M 冗余 sync 去除 | tensor_get 隐式同步 |
| cache export 禁用 | GGUF 路径不需要 |
| ODE steps cache 兼容 | n_timesteps mismatch 从 return false 改为 warning |

### 7.5 WS Handler (ws_handler.cpp)

| 修改 | 说明 |
|------|------|
| 滑窗 high=700/low=300 | F16 退化阈值前裁剪 |
| WS frame 计时 | prefill/generate/drain/total 日志 |
| n_ctx=8192 | 从 32768 减少，节省 KV cache 内存 |

---

## 8. WebSocket 协议

### 上行 (client → server)

```json
{"type": "session.init", "payload": {"mode": "full_duplex", "use_tts": true, "ref_audio": "<base64 float32 PCM 16kHz>"}}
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

## 9. 已知限制

1. **F16 精度退化**：CANN Flash Attention 全程 F16，n_past > ~770 时 softmax 精度不足导致 `///`。滑窗 high=700 缓解
2. **LLM ACL Graph 不可用**：LLM 和 TTS 共享 CANN1，ACL_MODEL_RI_CAPTURE_MODE_GLOBAL 设备级 capture 冲突
3. **ODE steps 不可减少**：prompt_cache 用 n_timesteps=5 预计算，改 3 导致 cache shape 不匹配
4. **Gateway worker 卡住**：前端异常断开后重启 gateway
5. **首次连接慢**：模型加载 + graph 编译 30-40 秒

---

## 10. 更新日志

- **2026-07-30**: 全双工基础实现，text_queue 竞态修复，TTS drain，T2W 分卡 NPU 0
- **2026-07-31**: listen→tts_bos 替换，current_turn_ended 修复，官方 Demo 连接
- **2026-08-04**: 对齐 Realtime API 协议 + 单工兼容 + 滑动窗口
- **2026-08-05**: VPM Flash Attention + CANN Graph (232→43ms)，TTS ACL Graph (310→102ms)，T2W ACL Graph + scale_bias NPU 支持 (272→238ms)，F16 精度退化分析
