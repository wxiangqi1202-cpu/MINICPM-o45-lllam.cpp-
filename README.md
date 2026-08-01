# MiniCPM-o 4.5 · llama.cpp-omni 部署文档 (Ascend 910B2)

## 环境信息

| 项 | 值 |
|---|---|
| 硬件 | 华为昇腾 910B2 × 8 (64GB HBM/卡) |
| CANN | 9.1.0-beta.1 (Docker 容器内) |
| 框架 | llama.cpp-omni (tc-mb/llama.cpp-omni, master 分支) |
| 模型 | MiniCPM-o 4.5 (Qwen3-8B backbone, 8.19B params) |
| 编译 | CANN 后端, OpenSSL OFF, `--allow-shlib-undefined` |

## 目录结构

```
MINICPM-llama/
├── llama.cpp-omni/          # 源码 + 编译产物
│   └── build/bin/            # llama-bench, llama-omni-server, specbench 等
├── MiniCPM-o-4_5-gguf/      # GGUF 模型 (仅保留 F16)
│   ├── MiniCPM-o-4_5-F16.gguf       # LLM (16GB)
│   ├── vision/                       # 视觉编码器 (1.1GB)
│   ├── audio/                        # 音频编码器 (0.6GB)
│   ├── tts/                          # TTS + Projector (1.1GB + 15MB)
│   └── token2wav-gguf/              # 声码器 (870MB)
├── minicpm_omni_benchmark/  # Benchmark 脚本 + 结果
├── omni_client.py            # Mac 全双工测试客户端
├── omni_doc.md               # 官方文档
└── README.md                 # 本文件
```

## 最优推理参数

### 环境变量 (必须设置)

```bash
export ASCEND_RT_VISIBLE_DEVICES=7        # 使用 NPU 7 (按需选择空闲卡)
export GGML_CANN_WEIGHT_NZ=off            # 关闭 NZ 分形格式, batch=1 提升 16%
export GGML_CANN_ACL_GRAPH=off            # 关闭 ACL 图, PP 微增
export GGML_CANN_PREFILL_USE_GRAPH=on     # prefill 用图, PP/TG 双向微增
```

### llama-bench (纯文本推理 benchmark)

```bash
# Baseline (无 draft)
llama-bench \
    -m MiniCPM-o-4_5-F16.gguf \
    -fa 1 -ngl 99 -r 5

# Speculative Decode (DFlash, +38%)
specbench \
    -m MiniCPM-o-4_5-F16.gguf \
    -md DFlash-Qwen3-8B-F16.gguf \
    -ngl 99 -ngld 99 -fa 1 \
    --spec-draft-n-max 1 \
    --spec-type draft-simple \
    -n 256 -p "prompt text"
```

### llama-omni-server (全模态推理服务, 最优配置)

```bash
llama-omni-server \
    -m MiniCPM-o-4_5-F16.gguf \
    -md DFlash-Qwen3-8B-F16.gguf \
    -ngl 99 -ngld 99 -fa 1 \
    --spec-draft-n-max 1 --spec-type draft-simple \
    --no-spec-draft-backend-sampling \
    --host 0.0.0.0 \
    --port 28099 \
    -c 8192 \                 # 上下文长度
    --device CANN1            # LLM 用 NPU 7, T2W 自动用 NPU 0
```

### Docker 启动命令

```bash
docker run -d --name omni-server --rm --privileged \
  -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -p 28099:28099 \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12 \
  bash -c "
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  export LD_LIBRARY_PATH=/workspace/MINICPM-llama/llama.cpp-omni/build/bin:\$LD_LIBRARY_PATH
  export ASCEND_RT_VISIBLE_DEVICES=7
  export GGML_CANN_WEIGHT_NZ=off
  /workspace/MINICPM-llama/llama.cpp-omni/build/bin/llama-omni-server \
    -m /workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf \
    --host 0.0.0.0 --port 28099 -c 8192 -ngl 99
  "
```

### 初始化全模态会话 (首次调用, 约 30-60s)

```bash
curl -X POST http://localhost:28099/v1/stream/omni_init \
  -H "Content-Type: application/json" \
  -d '{"media_type":2,"use_tts":true,"output_dir":"/tmp/omni_output"}'
```

## 性能数据 (最优配置, 2026-07-22 实测)

| 指标 | Baseline | Spec Decode | 提升 |
|------|---------|-------------|------|
| TG 吞吐 | 56.6 tok/s | **76.0 tok/s** | +34% |
| TPOT | 17.7 ms | **13.2 ms** | -25% |
| PP128 吞吐 | 3,946 tok/s | — | — |
| TTFT (pp1) | 18.0 ms | — | — |
| TTFT (pp32) | 24.1 ms | — | — |
| TTFT (pp128) | 32.4 ms | — | — |
| TTFT (pp256) | 42.4 ms | — | — |
| TTFT (pp512) | 85.7 ms | — | — |
| 显存 | 16 GB | 20.2 GB | +4.2GB (draft) |
| tok/run | 1.00 | 2.00 | +100% |

### 优化历程

| 阶段 | 优化 | TPOT | 累计提升 |
|------|------|------|---------|
| 起点 | Q4_0 无 FA | 71.5ms | 1.0x |
| +Flash Attention | `-fa 1` | 37.8ms | 1.9x |
| +F16 模型 | F16 替代 Q4_0 | 20.8ms | 3.4x |
| +NZ=off | `GGML_CANN_WEIGHT_NZ=off` | 17.8ms | 4.0x |
| +Speculative Decode | DFlash F16, n-max=1 | **13.2ms** | **5.4x** |

## 推测解码 (Speculative Decoding)

### 实现方式

使用 DFlash (deepseek-ai/dflash_qwen3_8b_block7) 作为 draft 模型，与 MiniCPM-o 4.5 (Qwen3-8B backbone) 配对。

**Draft 模型**: DFlash-Qwen3-8B-F16.gguf (4.2GB, 5层 transformer, 同 Qwen3 词表)
**来源**: https://huggingface.co/deepseek-ai/dflash_qwen3_8b_block7 (原始权重转 GGUF F16)

### 关键参数

```bash
specbench / llama-omni-server 启动参数:
  -md DFlash-Qwen3-8B-F16.gguf   # draft 模型路径
  -ngld 99                         # draft 全部放 NPU (F16 在 CANN 上最快)
  --spec-draft-n-max 1             # 每次只 draft 1 个 token (最优甜点!)
  --spec-type draft-simple         # 标准 draft-simple 模式
  --no-spec-draft-backend-sampling # 关闭 CANN 不支持的 TOP_K 采样, 额外 +3%
```

### 为什么 n-max=1 是最优

| draft-n-max | 草稿生成 | 平均接受 | tok/run | TG (tok/s) | TPOT (ms) | vs Baseline |
|:-----------:|:--------:|:--------:|:-------:|:----------:|:---------:|:-----------:|
| 0 (baseline)| 0 | — | 1.00 | 55.9 | 17.9 | — |
| **1** | **1** | **1 (100%)** | **2.00** | **77.4** | **12.9** | **+38%** |
| 2 | 2 | 1 (50%) | 2.00 | 64.8 | 15.4 | +16% |
| 3 | 3 | 1 (33%) | 2.00 | 54.8 | 18.2 | -2% |
| 5 | 5 | 1 (20%) | 2.00 | 43.8 | 22.8 | -22% |

**核心经验**: DFlash 首位 token 预测准确率 100%, 但第 2 位及之后 ~0%。原因:
- DFlash 设计为需要 target hidden states 输入 (类似 EAGLE/DSpark)
- llama.cpp `draft-simple` 模式把它当普通 AR 模型用, 只有 token embedding 输入
- 5 层 transformer 的 AR 能力不足以预测第 2 步
- CANN 每次 decode 有 ~3-5ms 固定开销, n-max 越大额外开销越多

**成本分析** (n-max=1):
- Draft 1 token 开销: 读 DFlash 4.2GB ≈ 4ms
- Target verify batch=2: 读 target 16.4GB ≈ 16ms
- 总计 20ms 得 2 token → 有效 TPOT = 10ms (理论), 实测 12.9ms (含同步开销)

### 转换 DFlash GGUF 步骤

```bash
# 1. 下载原始权重
curl -L -o dflash_raw/config.json "https://hf-mirror.com/deepseek-ai/dflash_qwen3_8b_block7/resolve/main/config.json"
curl -L -o dflash_raw/model.safetensors "https://hf-mirror.com/deepseek-ai/dflash_qwen3_8b_block7/resolve/main/model.safetensors"

# 2. 修改 config.json: "architectures": ["Qwen3ForCausalLM"] (原为 Qwen3DSparkModel)
# 3. 下载 Qwen3 tokenizer (tokenizer.json + tokenizer_config.json) 到同目录
# 4. 修改 convert 脚本跳过 fc.weight (DFlash 特有, llama.cpp 不需要)
# 5. 转换
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 convert_hf_to_gguf.py dflash_raw/ --outtype f16 --outfile DFlash-Qwen3-8B-F16.gguf
```

## 编译说明

```bash
# 在 CANN 9.1 容器内编译
docker run -it --rm -v /mnt/nvme1/wxq:/workspace \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12

# 容器内执行
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/MINICPM-llama/llama.cpp-omni

cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CANN=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined"

cmake --build build --config Release -j$(nproc) \
    --target llama-bench llama-omni-server llama-quantize llama-completion specbench
```

### 从 0 复现的完整步骤 (910B 避坑指南)

**第一步: 环境准备**
- 必须用 CANN 9.1 容器编译 (宿主机 8.3.RC1 缺 `aclnn_recurrent_gated_delta_rule.h`)
- 容器需挂载 driver/dcmi/npu-smi

**第二步: 下载模型**
- Target: `MiniCPM-o-4_5-F16.gguf` (赛题指定, 勿用 Q4/Q8 — CANN 反量化更慢)
- 全双工还需 audio/vision/tts/token2wav-gguf 子目录
- 用 ModelScope 下载 (HuggingFace 国内不通)

**第三步: 编译 (必须加 `--allow-shlib-undefined`)**
- `-DLLAMA_OPENSSL=OFF` 编 HTTP 版 (免证书)
- 编译 target 要包含 `specbench` (推测解码测试)

**第四步: 源码修复 (不修全双工必崩)**
- T2W/omni_free/omni_prepare_for_reuse 三处加 `aclrtSetDevice(0)` (CANN 设备上下文 per-thread)
- `GGML_OP_SQR` 改用 `aclnn_mul(x,x)` (原断言 src[1]==nullptr 在 TTS 模型图会崩)
- TTS 队列容量 1→4 (LLM 不阻塞)
- T2W CHUNK_SIZE 25→10 (声码器更快出声)

**第五步: DFlash Draft 模型转换**
- 改 config.json: `Qwen3DSparkModel` → `Qwen3ForCausalLM`
- 下载 Qwen3 tokenizer 放同目录
- convert 脚本跳过 `fc.weight` (DFlash 特有, llama.cpp 不认识; 带它会破坏模型加载导致接受率 0)
- `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 避免 torch_npu 报错

**第六步: Spec Decode 调参 (关键经验)**
- `--spec-draft-n-max 1` 是唯一有效值 (n-max≥2 时 DFlash 第 2 步 AR 预测偏离 + CANN 固定开销累积)
- `-ngld 99` draft 必须放 NPU (CPU 跑 F16 4.2GB 要 300ms/step)
- `--no-spec-draft-backend-sampling` 额外 +3% (避免 CANN 不支持的 TOP_K)
- EAGLE3 Speculator 在 CANN 上 segfault (架构算子不支持), 不可用

### 注意事项

- 宿主机 CANN 8.3.RC1 缺少 `aclnn_recurrent_gated_delta_rule.h`, 必须用 CANN 9.1 容器编译
- `-DLLAMA_OPENSSL=OFF` 编译 HTTP 版 server (不需要 SSL 证书)
- `--allow-shlib-undefined` 解决 CANN 驱动符号链接问题

## 源码修复 (本次优化完成)

| 修复 | 文件 | 效果 |
|------|------|------|
| T2W 线程 aclrtSetDevice | tools/omni/omni.cpp:8883 | TTS 声码器不再崩溃 |
| omni_free 设备上下文 | tools/omni/omni.cpp:4745 | 服务退出时不崩 |
| omni_prepare_for_reuse 设备上下文 | tools/omni/omni.cpp:4682 | 会话断连不崩, 支持多 session 重连 |
| GGML_OP_SQR CANN 算子 | ggml/src/ggml-cann/ggml-cann.cpp:1924 | Token2Wav 声码器 SQR 算子不再断言失败 |
| TTS 队列扩容 1→4 | tools/omni/omni.cpp:4277 | LLM 不再阻塞等 TTS, 真并行 |
| T2W CHUNK_SIZE 25→10→25 | tools/omni/omni.cpp (多处) | 10 快出声但卡顿，最终恢复 25（模型设计值），RTF 0.26 |

## 已知限制

1. **CANN 后端不支持 embedding output** — DFlash/EAGLE-3/MTP 等需要 target hidden states 的推测解码无法发挥全部潜力 (当前只能用 draft-simple 模式, 首位 100% 但后续 ~0%)
2. **量化模型在 NPU 上更慢** — Q4_0/Q8_0 需要反量化开销, F16 是最优选择
3. **KV cache 量化不可用** — CANN 未实现 SET_ROWS 算子, `--cache-type-k/v q8_0` 报错
4. **推测解码 n-max>1 无净收益** — DFlash 作为 AR 模型第 2 步即偏离 + CANN 固定开销高
5. **全双工 TTS 声码器在 CANN 上 RTF≈0.9-1.0** — 接近实时但无余量, 多模型共享 NPU 时卡顿

## 进一步优化方向

### 方向 1: 突破 embedding output 限制 (潜力最大, 预期 100+ tok/s)

当前 DFlash 的 `fc.weight (4096, 20480)` 设计为接收 target 5 层 hidden states (每层 4096, 拼为 20480) 做并行多位置预测。如果能实现:

```
Target decode 一步 → 导出 layer[1,9,17,25,33] hidden states → 传给 DFlash
DFlash fc(20480→4096) → 5层 transformer → 并行预测 7 个位置 (block_size=7)
→ verify batch=8, 预期接受 4-5 个 → 有效 TPOT ≈ 4-5ms → 200+ tok/s
```

**实现路径**:
- 修改 CANN 后端 `ggml_backend_cann_graph_compute` 支持中间 tensor 导出
- 或在 CPU 侧用 target 的前 N 层 + DFlash 做 hybrid 推理
- 等华为 CANN 升级支持 embedding output API

### 方向 2: 轻量 AR 模型理顺 draft 序列 (DSpark 思路)

DFlash 并行预测的多位置 token 可能单独看"近似正确", 但不是自回归连贯序列。
思路: DFlash 给出候选 token 集合 → 极轻量 AR 模型 (1-2层) 从第 1 位开始自回归选择/排序 → 提升后续位置接受率。

**挑战**: 需要自定义 draft pipeline, llama.cpp 无现成框架支持。

### 方向 3: T2W 声码器分卡 (全双工体验优化)

当前 LLM + TTS + T2W 全在一个 NPU, CANN 串行调度导致 T2W RTF≈1.0。
把 T2W 线程绑定到第二张 NPU (aclrtSetDevice(1)) → LLM 和 T2W 真正并行 → RTF 降到 ~0.4。

## 文件索引

| 文件 | 说明 |
|------|------|
| `llama.cpp-omni/build/bin/llama-bench` | LLM 性能测试工具 |
| `llama.cpp-omni/build/bin/specbench` | 推测解码性能测试工具 |
| `llama.cpp-omni/build/bin/llama-omni-server` | 全模态推理服务 (含源码修复) |
| `llama.cpp-omni/build/bin/llama-completion` | 文本补全工具 |
| `MiniCPM-o-4_5-gguf/DFlash-Qwen3-8B-F16.gguf` | DFlash draft 模型 (F16, 4.2GB) |
| `MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf` | Target LLM (F16, 16GB) |
| `minicpm_omni_benchmark/results/tuning_sweep_r2.json` | CANN 参数调优结果 |
| `minicpm_omni_benchmark/results/llama_bench_npu5_now.json` | Baseline benchmark |
| `duplex_test_v2.py` | 全双工 headless 测试客户端 (websocket-client) |
| `omni_web.html` | Mac Web 全双工对话页面 |
| `omni_client.py` | Mac 全双工测试客户端 (麦克风) |
| `omni_doc.md` | llama.cpp-omni 官方使用文档 |
