# MiniCPM-o 4.5 · llama.cpp-omni 部署文档 (Ascend 910B2)

## 环境信息

| 项 | 值 |
|---|---|
| 硬件 | 华为昇腾 910B2 × 8 (64GB HBM/卡) |
| CANN | 9.1.0-beta.1 (Docker 容器内) |
| 框架 | llama.cpp-omni (tc-mb/llama.cpp-omni, master 分支) |
| 模型 | MiniCPM-o 4.5 (Qwen3-8B backbone, 8.19B params) |
| 编译 | CANN 后端, OpenSSL OFF, `--allow-shlib-undefined` |
| NPU 分配 | CANN1(NPU 7) = LLM + TTS, CANN0(NPU 0) = VPM + APM + T2W |

## 目录结构

```
MINICPM-llama/
├── llama.cpp-omni/          # 源码 + 编译产物
│   └── build/bin/            # llama-omni-server 等
├── MiniCPM-o-4_5-gguf/      # GGUF 模型 (仅保留 F16)
│   ├── MiniCPM-o-4_5-F16.gguf       # LLM (16GB)
│   ├── DFlash-Qwen3-8B-F16.gguf     # Draft 模型 (4.2GB)
│   ├── vision/                       # 视觉编码器 (1.1GB)
│   ├── audio/                        # 音频编码器 (0.6GB)
│   ├── tts/                          # TTS + Projector
│   └── token2wav-gguf/              # 声码器 (~870MB)
├── demo/                    # 前端 + Gateway
│   ├── gateway.py            # HTTPS 网关 (端口 8008)
│   ├── static/omni/          # 视频双工前端
│   └── certs/                # 自签名 SSL 证书
├── tests/                    # 测试脚本
│   ├── duplex_hotstart_prof.py  # 热启动性能测试
│   ├── duplex_perf_measure.py   # 全双工性能测量
│   └── speak_rtf_benchmark.py   # SPEAK RTF 基准测试
└── README.md                 # 本文件
```

## 快速启动

### 1. 启动推理容器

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

## 性能数据（2026-08-05 实测，commit 7ba48eb）

### SPEAK 生成阶段各阶段耗时（热启动）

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

### SPEAK 生成阶段 RTF

| 指标 | 值 |
|------|-----|
| T2W RTF (median) | 0.24 |
| T2W RTF (min) | 0.23 |
| SPEAK RTF (pipeline 稳态) | 0.24 |
| SPEAK RTF (首响串行) | 0.45 |

### 纯文本推理性能

| 指标 | Baseline | Spec Decode | 提升 |
|------|---------|-------------|------|
| TG 吞吐 | 56.6 tok/s | 76.0 tok/s | +34% |
| TPOT | 17.7 ms | 13.2 ms | -25% |

## 全双工关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| temperature | 0.7 | 采样温度 |
| top_k | 20 | 采样范围 |
| top_p | 0.8 | 核采样 |
| repetition_penalty | 1.05 | 防重复 (window=512) |
| max_new_speak_tokens_per_chunk | 20 | 每帧最多 20 个 text token |
| 文本长度限制 | 28 字符 | 超过强制 chunk_eos |
| force_listen_count | 3 | 开头 3 帧强制 listen |
| vision 帧率 | 每 3 帧 1 次 | 平衡音视频 token 比例 |
| max_slice_nums (duplex) | 0 | 仅 overview，64 tokens/帧 |
| 滑动窗口 high_water | 700 tokens | F16 精度退化阈值前裁剪 |
| 滑动窗口 low_water | 300 tokens | 裁剪目标 |
| n_ctx | 8192 | KV cache 容量 |

## 全双工状态机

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

## 性能优化记录

### VPM 优化（232ms → 43ms，-82%）

| 优化 | Commit | 效果 |
|------|--------|------|
| Flash Attention 替换手动 attention | d0a6873 | 232ms → 203ms |
| CANN ACL Graph 启用 | a4653aa | 203ms → 134ms |
| ACL Graph 仅对 VPM 启用（避免 LLM/TTS 冲突） | ec674b9 | 修复崩溃 |

### TTS 优化（310ms → 102ms，-67%）

| 优化 | Commit | 效果 |
|------|--------|------|
| ACL Graph 启用（双工模式） | b50cabc | 250ms → 102ms |
| 双工/单工模式分离 | f470f07 | 单工不崩溃 |

### T2W 优化（272ms → 238ms，-13%）

| 优化 | Commit | 效果 |
|------|--------|------|
| 常量持久化 + 去冗余 sync + 去 cache export | f2c1063 | 272ms → 261ms |
| scale_bias(bias≠0) NPU 原生支持 | ad6d500 | VOC 114ms → 103ms |
| T2W ACL Graph 启用 | 7ba48eb | T2M 148ms → 111ms |

### LLM 配置

| 配置 | 说明 |
|------|------|
| Flash Attention 开启 | -fa 1，18ms/token |
| ACL Graph 关闭 | 与 TTS 共享 CANN1，设备级 capture 冲突 |
| 滑窗 high=700/low=300 | F16 softmax 在 n_past>770 时精度退化，滑窗在阈值前裁剪 |

## 已知限制

1. **F16 精度退化**：CANN Flash Attention 全程 F16 计算，n_past > ~770 时 softmax 精度不足导致模型输出 `///`。滑窗 high=700 在退化阈值前裁剪缓解
2. **LLM ACL Graph 不可用**：LLM 和 TTS 共享 CANN1，ACL_MODEL_RI_CAPTURE_MODE_GLOBAL 是设备级 capture，会阻塞 TTS 的同步 memcpy
3. **ODE steps 不可减少**：prompt_cache 用 n_timesteps=5 预计算，改为 3 会导致 cache shape 不匹配
4. **Gateway worker 卡住**：前端异常断开后 gateway 可能不释放 worker，重启 gateway 可恢复
5. **首次连接慢**：模型加载 + graph 编译需 ~30-40 秒

## 编译说明

```bash
# 在 CANN 9.1 容器内
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/MINICPM-llama/llama.cpp-omni

cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CANN=ON \
    -DUSE_ACL_GRAPH=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined"

cmake --build build --config Release -j$(nproc) \
    --target omni llama-omni-server
```

## Git 历史

```
7ba48eb perf(t2w): 启用 T2W ACL Graph + 修复 ODE steps cache 兼容性
ad6d500 perf(cann): 支持 ggml_scale_bias(bias≠0) 消除 Snake activation CPU fallback
f2c1063 perf(t2w): 常量持久化 + 去除冗余同步和cache export
f470f07 revert: 恢复 LLM Flash Attention，调整滑窗参数
0acbf15 fix: 禁用 LLM Flash Attention 修复 F16 精度退化 + 启用 LLM ACL Graph
b50cabc perf(tts): enable ACL graph for TTS via async memcpy during capture
ec674b9 fix(vpm): enable ACL graph only for VPM, not LLM
a4653aa perf(vpm): enable CANN graph + add VPM profiling
d0a6873 perf(vpm): enable Flash Attention for ViT self-attention
39bec02 fix: 对齐 Realtime API 协议 + 单工兼容 + 滑动窗口
0a6e2ac fix: 视频全双工推理修复
a22ac4a fix: 对齐 Python 参考实现的 turn_eos 处理逻辑
837c352 tune: force_listen=1, listen_replace_count=1, TTS n_ctx=4096, buffer=400ms
f8ca111 fix: ACL graph 捕获期间 memcpy 崩溃 + TTS 归位 NPU7 + 前端缓冲 800ms
181f45b perf: move head_code matmul to NPU + TTS to NPU0
68fa504 improve: audio duplex stability and turn management
60556bf working state: audio duplex functional
```
