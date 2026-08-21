# MiniCPM-o 4.5 Ascend 910B2 优化复现说明

本文档是提交包的外层复现入口。主源码包为 `llama.cpp-omni.zip`；模型权重、评测数据、构建产物和运行结果不在主源码包内。

## 4.1 基本信息

- 提交者：`wxiangqi1202-cpu`（wxq）
- 队伍名：`kerker`（wxq）
- 联系方式：`wxiangqi1202@gmail.com/15225695082`
- 官方仓库：`https://github.com/tc-mb/llama.cpp-omni.git`
- 开发基线分支：`bench/huawei`
- 官方基线提交：`b06198f4a626da7e56e3735e45e29c4206922c21`
- 最终优化提交：`1e06731023a22306ba6973e2b1bee876403ace93`
- 主源码包：`llama.cpp-omni.zip`
- 主源码包 SHA256：`81a2088c55f5c225555f0f832100ce1ff6ed4deecaa6a61ca39499e5bc615464`

### 4.1.1 需要重点复核的架构级改动

本提交包含需要重点复核的架构级改动：

1. 双 NPU 异步流水线：媒体编码和 Token2Wav 放在逻辑设备 `CANN0`，LLM 与 TTS 放在 `CANN1`；模块通过异步队列并行执行。
2. 双工解码与语音调度：调整 `LISTEN/SPEAK` 状态流转、LLM→TTS→Token2Wav 队列、barge-in 判定和流式输出。
3. Token2Wav 流式窗口：非 final 双工窗口必须积满 28 个 token 后才生成 WAV；短窗口仅允许 final/flush，保证合法 Core WAV 为 24000 样本。
4. CANN Graph 与 Flash Attention：启用选择性 ACL Graph、视觉 Flash Attention 和按 KV 长度回退的 LLM Flash Attention。
5. 原生 CANN 卷积：HiFi-GAN 的 Conv1D 通过 `ggml_conv_2d_direct` 映射到 `aclnnConvolution`，替代 im2col + matmul。

本提交仍保持官方 `evaluation/README.md` 定义的帧编号、阶段字段、Core 筛选、pooled 聚合和有效性检查。最终自测的 `batch_validity` 全部通过，无自定义 RTF 公式。

### 4.1.2 已验证环境

| 项目 | 版本或配置 |
|---|---|
| 目标硬件 | 2 × Ascend 910B2，单卡 64GB HBM |
| 主机系统 | Ubuntu 22.04.5 LTS，Linux 5.15.0-164-generic，aarch64 |
| NPU 驱动工具 | `npu-smi 25.0.rc1.2` |
| CANN | `9.1.0-beta.1` |
| CANN Docker | `quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12` |
| 镜像 digest | `sha256:5e6134b507c4bd39b69aede48048cc1ca972c04605b4519d78fbc8144f43ded7` |
| GCC / G++ | 11.4.0 |
| CMake | 3.22.1 |
| 构建类型 | Release |
| 模型 | MiniCPM-o 4.5 F16 GGUF |

## 4.2 优化说明

### 4.2.1 CANN 后端算子覆盖

主要文件：

- `ggml/src/ggml-cann/aclnn_ops.cpp`
- `ggml/src/ggml-cann/aclnn_ops.h`
- `ggml/src/ggml-cann/ggml-cann.cpp`

修改内容与原理：

- 为 `GGML_OP_SCALE` 增加非零 bias 支持，使用 ACL `Muls + Adds`，使带偏置 scale 不再回退 CPU。
- 新增 `GGML_OP_CONV_2D` CANN 实现，读取 stride、padding、dilation 后调用 `aclnnConvolution`。
- 实现 `cross_entropy_loss` 的 ACLNN 路径，使用 `aclnnSoftmaxCrossEntropyWithLogits` 和 `aclnnReduceSum`；该路径主要用于训练/验证，不参与本次推理成绩。
- Flash Attention 改用 F16 additive PSE 路径，减少额外 BOOL mask 构造和转换。

适用条件与限制：

- 需要 CANN 9.1 和对应 910B OPS；其他 CANN 版本必须重新验证算子签名与精度。
- Flash Attention mask 路径与上游实现不同，长 KV 场景通过 `LLAMA_FA_DECODE_MAX_KV` 回退。
- 新增算子不改变模型权重，但可能改变浮点计算顺序；本提交使用 F16 权重完成 Video-MME、Daily-Omni、TTS 和 RTS 链路验证。

### 4.2.2 ACL Graph、异步拷贝与性能观测

主要文件：`ggml/src/ggml-cann/ggml-cann.cpp`。

修改内容与原理：

- 增加 H2D、D2H、D2D memcpy 计数与字节统计。
- 增加 op 级、graph execute、TTS graph cache 的采样计时。
- graph capture 前同步 stream，避免未完成异步任务进入 capture。
- 增加 capture 深度检查，捕获 capture 期间发生 host set-tensor 的不兼容路径。
- async set/get 不再重复绑定设备，依赖调用线程已绑定正确 CANN device，减少热路径开销。

行为影响与限制：

- profiling 信息输出到 stderr，会增加少量日志量。
- `GGML_CANN_ACL_GRAPH=off` 是全局默认；VPM、TTS、Token2Wav 可在代码内部按模块临时启用。
- `GGML_CANN_PREFILL_USE_GRAPH=on` 只应在已验证的 910B2/CANN 9.1 环境使用。

### 4.2.3 LLM 图与 Flash Attention 策略

主要文件：

- `include/llama.h`
- `src/llama-context.cpp`
- `src/llama-graph.cpp`
- `src/llama-model.cpp`
- `src/llama-model.h`
- `src/models/llama.cpp`
- `src/models/models.h`

修改内容与原理：

- 新增 `llama_model_set_no_logits()`，embedding/draft 场景可跳过 lm_head 和 logits buffer。
- CANN AUTO 模式不再无条件关闭 Flash Attention。
- `LLAMA_FA_DECODE_MAX_KV` 控制 decode FA 的最大 KV 长度；超过阈值走非 FA 路径，兼顾速度和长上下文精度。

行为影响与限制：

- `no_logits` 默认关闭；错误地对需要 logits 的模型启用会导致 logits 不可用。
- 本次复现使用 `LLAMA_FA_DECODE_MAX_KV=512`。
- FA 开关会改变中间精度和显存占用，不能脱离 F16 精度验证单独修改。

### 4.2.4 推测解码兼容和工具

主要文件：

- `common/speculative.cpp`
- `conversion/base.py`
- `conversion/qwen.py`
- `src/models/qwen3.cpp`
- `tools/specbench/CMakeLists.txt`
- `tools/specbench/specbench.cpp`

修改内容与原理：

- draft context 使用自身 batch/ubatch 重建输入 batch。
- MTP draft 缺少 pre-norm embedding 时跳过，避免空指针。
- 转换器允许跳过无法映射的实验张量。
- 新增 `specbench`，用于 target/draft 吞吐和 TPOT 测试。

已知限制：

- 当前兼容检查会绕过 target/draft vocab 类型校验，仅允许在确认词表语义兼容时使用。
- DFlash 字段属于实验脚手架，尚未形成完整推理图，不计入本次正式性能结果。
- `specbench` 是第一方新增工具；本提交未引入新的第三方库。

### 4.2.5 双 NPU Omni 流水线与 TTS

主要文件：

- `tools/omni/omni.cpp`
- `tools/omni/omni.h`
- `tools/omni/test/test-duplex.cpp`

修改内容与原理：

- 双工 decode 改为逐 token 流程，调整 `turn_eos`、`listen`、`chunk_eos` 的状态转换，并增加非有限 logits 保护。
- TTS 和 Token2Wav worker 增加 `processing` 状态，服务端可区分队列为空和仍在计算。
- TTS `head_code` 的 768×6562 投影改为预构建 GGML graph；优先放在 `OMNI_TTS_CANN_DEVICE`，失败时回退 CPU backend。
- 双工 TTS 跳过会触发大规模 graph 重编译的 condition prefill；单工模式仍保留。
- 模块拓扑为：`CANN0 = VPM/APM/Token2Wav`，`CANN1 = LLM/TTS/head_code`。

行为、内存与启动时间：

- 双卡会分别加载媒体/声码器和 LLM/TTS 状态，总 HBM 占用高于单卡最小部署，但允许模块并行。
- 首次启动包含模型加载、TTS warmup 和 ACL Graph capture，实测约 20–30 秒；每个正式 RTS 输入之间按官方规则完整重启。
- 双工控制 token 的解释发生变化，旧客户端必须使用当前协议和模型模板。

### 4.2.6 Token2Wav 和声码器

主要文件：

- `tools/omni/token2wav/token2wav-impl.cpp`
- `tools/omni/token2wav/token2wav-impl.h`
- `tools/omni/token2wav/token2wav.cpp`
- `tools/omni/omni.cpp`

修改内容与原理：

- HiFi-GAN Conv1D 通过 reshape 后调用 `ggml_conv_2d_direct`，由 CANN 映射至 `aclnnConvolution`。
- fused QKV loader 接受 F16 tensor。
- CANN backend 在 CANN/CUDA 同时编译时优先用于 Flow/UE loader。
- 增加运行时 speaker embedding 和带 speaker 的 prompt-cache restart API。
- 修复异步竞态：双工非 final 窗口不足 28 token 时不执行 Token2Wav；短窗口只在 final/flush 处理。该约束保证合法 Core WAV 为 24000Hz 下 24000 样本。

适用条件与限制：

- 28-token 窗口约束可能略增加首包等待，但避免 800ms Core WAV 导致官方有效性检查失败。
- final/flush WAV 允许短于 1 秒，并按官方规则作为尾帧排除，不进入 Core RTF。
- Token2Wav 模型必须与 MiniCPM-o 4.5 的 `token2wav-gguf` 文件匹配。

### 4.2.7 视觉和音频编码

主要文件：

- `tools/omni/vision.cpp`
- `tools/omni/audition.cpp`

视觉修改：

- VPM attention 从手工 `KQ → softmax → V` 攓为 `ggml_flash_attn_ext`，K/V 在需要时转换 F16。
- bicubic resize 按行拆分到最多 4 个 CPU worker。
- 2D sin/cos position embedding 按 `(embed_dim, width, height)` 缓存。
- 增加 VPM graph build/compute profiling。

音频修改：

- average pooling 从 `ggml_pool_1d` 改为 reshape + sum_rows + scale，便于后端覆盖。
- APM 仍与 VPM 并行；RTF encode 阶段按官方口径取 `max(VPM, APM)`。

限制：不同尺寸首次进入 position cache 和 graph cache 时存在冷启动；正式 RTF 通过每个 turn 去首帧排除该影响。

### 4.2.8 WebSocket、媒体协议和语音门控

主要文件：

- `tools/server/ws_handler.cpp`
- `tools/server/ws_handler.h`
- `tools/server/protocol.cpp`
- `tools/server/protocol.h`
- `tools/server/server-omni.cpp`
- `tools/server/server.cpp`

修改内容与原理：

- 新增 RMS 语音门控，分别配置 start、continue、end-silence 和 barge-in 阈值。
- 支持 `media_chunks`，每个 chunk 可携带 Base64 audio/image。
- `listen` delta 可带 `interrupted=true`，用于中断当前语音输出。
- voice reference 可从顶层 `ref_audio_base64` / `tts_ref_audio_base64` 读取。
- 清理连续问号形式的音频 token 解码噪声。
- HTTPS/HTTP server 构造和 WebSocket backend 参数路径重新整理。

行为影响与限制：

- RMS 阈值会改变 LISTEN/SPEAK 切换和 barge-in 灵敏度，必须与前端采样率及增益匹配。
- 当前正式 RTF 使用官方客户端参数，不通过修改阈值获取额外计算时间。

### 4.2.9 精度、内存和第三方代码总结

- 精度：不修改提交包中的模型权重；F16 运行必须设置 `GGML_CANN_WEIGHT_NZ=off`。Flash Attention 和 pooling 会改变浮点顺序，已通过官方链路自测，但不声明任意输入上 bitwise 一致。
- 内存：双卡部署复制部分上下文和 graph cache；`no_logits` 可在特定模型减少 lm_head 计算和 logits buffer。
- 启动：ACL Graph、TTS、VPM、Token2Wav 首次 warmup 增加启动时间，换取稳定阶段吞吐。
- 日志：保留后端 profiling 输出，便于人工复核阶段时间。
- 第三方代码：没有新增第三方源码或依赖；继续使用上游仓库已有依赖及其许可证。新增 `specbench` 和所有优化代码均为本提交的一部分。

## 4.3 构建与运行

### 4.3.1 前置条件

主机需要：

- Linux aarch64；已验证 Ubuntu 22.04。
- 两张可用 Ascend 910B2，驱动和固件与 CANN 9.1 兼容。
- Docker Engine，当前用户可执行 `docker run`。
- Git、unzip、Python 3、Python venv、ffmpeg。
- 评测 Python 环境需安装 `numpy`、`soundfile`、`pyarrow`、评测脚本声明的其余依赖；TTS WER/SIM 还需要 FunASR、PyTorch/S3PRL 对应依赖。

Ubuntu 常用基础包：

```bash
sudo apt-get update
sudo apt-get install -y git unzip python3 python3-venv python3-pip ffmpeg
```

拉取已验证 CANN 镜像：

```bash
export CANN_IMAGE=quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12
docker pull "$CANN_IMAGE"
docker image inspect "$CANN_IMAGE"
```

镜像 digest 应为：

```text
sha256:5e6134b507c4bd39b69aede48048cc1ca972c04605b4519d78fbc8144f43ded7
```

### 4.3.2 路径变量

以下示例不依赖提交者机器路径。所有变量必须替换成复现机器上的绝对路径：

```bash
export SUBMISSION_ROOT=/path/to/Submission-MINICPM
export SOURCE_DIR="$SUBMISSION_ROOT/llama.cpp-omni"
export RUNTIME_DIR="$SUBMISSION_ROOT/runtime-910b2"
export MODEL_DIR=/path/to/MiniCPM-o-4_5-gguf
export ASSETS_DIR=/path/to/evaluation-assets
export EVAL_PYTHON=/path/to/eval-venv/bin/python
export HOST_MOUNT=/path/containing/source-model-and-assets
export DEVICE_IDS=0,1
export RTS_DEVICE_ID=0
export CANN_IMAGE=quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12
```

变量含义：

- `SUBMISSION_ROOT`：外层提交目录，包含 ZIP、README 和复现脚本。
- `SOURCE_DIR`：解压后的主仓库根目录。
- `RUNTIME_DIR`：复现脚本生成 wrapper 和 env 的目录，不属于源码包。
- `MODEL_DIR`：MiniCPM-o 4.5 F16 GGUF 根目录。
- `ASSETS_DIR`：评测数据和打分模型根目录。
- `EVAL_PYTHON`：已安装评测依赖的 Python。
- `HOST_MOUNT`：上述路径共同所在的宿主目录；Docker 按相同绝对路径挂载。
- `DEVICE_IDS`：双卡物理编号，顺序必须是媒体/Token2Wav 卡在前，LLM/TTS 卡在后。
- `RTS_DEVICE_ID`：RTS worker 标识；双卡服务实际仍由 wrapper 暴露 `DEVICE_IDS` 中两张卡。

### 4.3.3 模型目录

模型和任何优化/转换后的 GGUF 均不得打入提交包。预期结构：

```text
$MODEL_DIR/
├── MiniCPM-o-4_5-F16.gguf
├── vision/MiniCPM-o-4_5-vision-F16.gguf
├── audio/MiniCPM-o-4_5-audio-F16.gguf
├── tts/MiniCPM-o-4_5-tts-F16.gguf
├── tts/MiniCPM-o-4_5-projector-F16.gguf
└── token2wav-gguf/
    ├── encoder.gguf
    ├── flow_extra.gguf
    ├── flow_matching.gguf
    ├── hifigan2.gguf
    └── prompt_cache.gguf
```

本提交未量化或重新转换官方 MiniCPM-o 权重，使用官方 F16 GGUF。若复现者自行转换，必须记录原模型版本、转换脚本提交、完整命令、量化类型和输出 SHA256，并单独存放结果，不能放入 `llama.cpp-omni.zip`。

### 4.3.4 数据与打分模型目录

```text
$ASSETS_DIR/
├── videomme/
│   ├── test-00000-of-00001.parquet
│   └── data/*.mp4
├── daily-omni/
│   └── daily_omni.jsonl
├── seedtts_testset_zh/zh/
│   └── meta.lst
├── paraformer-zh/
├── s3prl/
├── wavlm_large.pt
├── wavlm_large_finetune.pth
└── Step-Audio-2-mini/token2wav/
```

评测数据、打分模型、生成 WAV 和结果日志都不属于主源码包。

### 4.3.5 校验并解压源码

```bash
cd "$SUBMISSION_ROOT"
sha256sum -c llama.cpp-omni.zip.sha256
unzip llama.cpp-omni.zip
cd "$SOURCE_DIR"
git status --short
```

ZIP 解压后只有一个顶层目录 `llama.cpp-omni/`。若使用 ZIP 而不是保留的 Git 工作树，`git status` 可省略。

### 4.3.6 完整 CMake 构建

推荐在 CANN Docker 内编译，避免宿主 Toolkit 版本不一致：

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$HOST_MOUNT:$HOST_MOUNT" \
  "$CANN_IMAGE" \
  bash -lc '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cmake -S "$1" -B "$1/build" \
      -DGGML_CANN=ON \
      -DGGML_CCACHE=OFF \
      -DUSE_ACL_GRAPH=ON \
      -DLLAMA_CURL=OFF \
      -DLLAMA_OPENSSL=OFF \
      -DSOC_TYPE=Ascend910B \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
      -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--allow-shlib-undefined
    cmake --build "$1/build" \
      --target \
        llama-omni-server \
        llama-omni-eval-cli \
        llama-omni-eval-daily-cli \
        llama-omni-tts-eval \
      -j 32
  ' bash "$SOURCE_DIR"
```

预期产物：

```text
$SOURCE_DIR/build/bin/llama-omni-server
$SOURCE_DIR/build/bin/llama-omni-eval-cli
$SOURCE_DIR/build/bin/llama-omni-eval-daily-cli
$SOURCE_DIR/build/bin/llama-omni-tts-eval
$SOURCE_DIR/build/bin/libggml-cann.so
$SOURCE_DIR/build/bin/libomni.so
```

检查 CANN 配置：

```bash
grep -E '^(GGML_CANN|USE_ACL_GRAPH|CMAKE_BUILD_TYPE|CMAKE_EXE_LINKER_FLAGS|CMAKE_SHARED_LINKER_FLAGS):' \
  "$SOURCE_DIR/build/CMakeCache.txt"
```

### 4.3.7 使用外层复现脚本

外层提供 `reproduce_910b2.sh`。为避免依赖提交者目录，调用时显式覆盖所有路径：

```bash
COMMON_ENV=(
  ROOT_DIR="$SUBMISSION_ROOT"
  SOURCE_DIR="$SOURCE_DIR"
  RUNTIME_DIR="$RUNTIME_DIR"
  HOST_MOUNT="$HOST_MOUNT"
  MODEL_DIR="$MODEL_DIR"
  ASSETS_DIR="$ASSETS_DIR"
  EVAL_PYTHON="$EVAL_PYTHON"
  DEVICE_IDS="$DEVICE_IDS"
  RTS_DEVICE_ID="$RTS_DEVICE_ID"
  CANN_IMAGE="$CANN_IMAGE"
)

env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" check
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" prepare
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" build
```

`prepare` 会生成：

```text
$RUNTIME_DIR/eval-910b2.env
$RUNTIME_DIR/runtime.env
$RUNTIME_DIR/bin/cli-wrapper
$RUNTIME_DIR/bin/omni-server-wrapper
```

这些文件包含运行机路径，因此只在复现机生成，不放入主源码 ZIP。

复现 wrapper 还必须负责服务进程的完整生命周期，而不能只负责启动。评测会在相邻输入之间终止 wrapper 并重新启动服务；wrapper 收到 `SIGTERM` / `SIGINT` 后，应同步停止其启动的子进程或容器，并释放监听端口、NPU 进程和临时资源。对于 Docker 部署，Docker 客户端退出不一定会停止容器，因此 wrapper 必须显式清理容器，并确保在评测停止超时内完成。

### 4.3.8 必需运行变量

```bash
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE_IDS"
export GGML_CANN_WEIGHT_NZ=off
export GGML_CANN_ACL_GRAPH=off
export GGML_CANN_PREFILL_USE_GRAPH=on
export LLAMA_FA_DECODE_MAX_KV=512
export OMNI_T2W_CANN_DEVICE=0
export OMNI_TTS_CANN_DEVICE=CANN1
export OMNI_TTS_CANN_DEVICE_INDEX=1
```

约束：

- `DEVICE_IDS` 顺序决定逻辑设备映射；例如 `0,1` 表示物理 0→`CANN0`、物理 1→`CANN1`。
- 服务设备拓扑与评测 worker 拓扑是两层概念：一个服务实例可以占用一个多卡设备组，而不是默认每张物理卡各启动一个服务。多卡流水线、TP 或 PP 部署应由 wrapper 向单个服务暴露完整设备组，再按“每个设备组一个 worker”配置 RTS；若把组内物理卡拆成独立 worker，服务可能只看到部分设备，导致拓扑不完整或 `CANN1` 等逻辑设备不可用。
- F16 必须保持 `GGML_CANN_WEIGHT_NZ=off`。
- 全局 ACL Graph 保持 `off`；模块级 graph 由代码按已验证路径启用。
- `LLAMA_FA_DECODE_MAX_KV=512` 是本次验证值。

### 4.3.9 启动双卡服务

推荐使用生成的 wrapper，它会挂载驱动、加载 CANN 环境并设置双卡拓扑：

```bash
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" server
```

等价的核心服务参数：

```bash
"$SOURCE_DIR/build/bin/llama-omni-server" \
  -m "$MODEL_DIR/MiniCPM-o-4_5-F16.gguf" \
  -ngl 99 \
  --host 0.0.0.0 \
  --port 28100 \
  --flash-attn on \
  --ctx-size 32768 \
  --parallel 4 \
  --device CANN1
```

服务地址与最小检查：

```bash
curl --fail http://127.0.0.1:28100/health
```

预期：约 20–30 秒模型加载和 warmup 后，`/health` 返回 HTTP 200。若立即出现 `invalid device: CANN1`，检查 `ASCEND_RT_VISIBLE_DEVICES` 是否包含两张卡且顺序正确。

### 4.3.10 最小官方 RTS 自测

先生成官方格式的 1 秒 WAV/JPG 输入；结果位于 `.gitignore` 路径，不进入源码包：

```bash
cd "$SOURCE_DIR/evaluation"
"$EVAL_PYTHON" judge-final/scripts/make_test_case.py
```

运行 RTS：

```bash
export EVAL_CONFIG="$RUNTIME_DIR/eval-910b2.env"
./run_eval.sh rts --run-dir output/rts-self-test --keep-going
```

预期输出：

```text
RTS 输入类型  : test_case
RTS 分配      : round_robin  轮数=1
...
batch_validity:
  data_valid: true
  realtime_eligible: true
```

单公开样例的 Core 帧可能不足，不能据此预测正式成绩。命令正常结束或生成汇总文件也不代表主 RTF 有效；必须确认 `batch_pooled_report.json` 中 `batch_core_rtf` 非空，并且 `batch_validity` 的 `data_valid`、`realtime_eligible`、`core_sufficient`、`score_eligible` 全部为 `true`。任一条件不满足时，该批次只能用于排障，不能报告为有效 RTF。

### 4.3.11 四任务 Smoke 与全量评测

Smoke：

```bash
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" smoke
```

从检查、编译到 Smoke 一次执行：

```bash
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" all
```

全量：

```bash
env "${COMMON_ENV[@]}" "$SUBMISSION_ROOT/reproduce_910b2.sh" full
```

也可直接使用源码内官方入口：

```bash
cd "$SOURCE_DIR/evaluation"
EVAL_CONFIG="$RUNTIME_DIR/eval-910b2.env" \
  ./run_all.sh \
    --tasks rts,tts,daily-omni,videomme \
    --full \
    --no-build \
    --keep-going
```

输出默认位于：

```text
$SOURCE_DIR/evaluation/output/<timestamp>/
```

关键文件：

```text
summary_rts.json
metrics_rts.json
rts_runs/<batch>/batch_pooled_report.json
tts_seed/wav_res_ref_text.wer
tts_seed/wav_res_ref_text.sim
```

常见错误：

- `C++ server port ... occupied`：确认上一次 server 容器已经停止。
- `Permission denied: stage_timing.jsonl`：使用提供的 wrapper；它设置可写 umask，并在输入间 kill 旧容器。
- `CORE_WAV_NOT_24000_SAMPLES`：确认使用最终 HEAD，非 final T2W 必须积满 28-token 窗口。
- `No running processes found` 但 HBM 仍高：等待驱动释放数秒后再启动下一次测试。
- TTS `code 127`：确认容器内已 source CANN `set_env.sh`，且 `LD_LIBRARY_PATH` 包含 `build/bin`。

## 4.4 MiniCPM-o Demo 集成与复现

本提交通过主源码中的 Backend 协议接入官方 MiniCPM-o Demo。仓库外适配文件统一位于 `integration-support.zip`，复现不依赖提交者个人目录、内网地址、未提供脚本或常驻服务。

### 4.4.1 组件关系与数据流

```text
Browser
  │ HTTPS 页面 / WSS /v1/realtime
  ▼
Gateway (:8006 对外，:8007 Worker 注册)
  │ HTTP 健康检查 / WebSocket 转发
  ▼
Worker (:22400)
  │ WS /backend + HTTP session close
  ▼
llama-omni-server (:28100)
  ├─ CANN0: VPM / APM / Token2Wav
  └─ CANN1: LLM / TTS
```

Gateway 和 Worker 不加载模型。首次浏览器会话通过 Backend 的 `/backend` 初始化 Omni、TTS 和 Token2Wav；一个 Worker 对应一个双卡服务设备组，不按物理卡拆成两个 Worker。

服务启动顺序必须是：`Backend → Worker → Gateway → 注册 Worker`。停止顺序相反，确保 Gateway 不再分配请求后再释放模型和 NPU。

### 4.4.2 地址、端口和协议

| 链路 | 默认地址或接口 | 协议与用途 |
|---|---|---|
| Browser→Gateway | `https://HOST:8006/omni`、`/audio_duplex` | HTTPS 页面 |
| Browser→Gateway | `/v1/realtime?mode=video|audio|chat` | WSS + UTF-8 JSON |
| Gateway registry | `http://127.0.0.1:8007/internal/workers/{id}` | HTTP PUT 动态注册 |
| Gateway→Worker | `http://127.0.0.1:22400/health`、`/v1/worker/duplex` | HTTP / WebSocket |
| Worker→Backend | `ws://127.0.0.1:28100/backend` | Backend 数据通道 |
| Worker→Backend | `POST /sessions/{session_id}/close` | 会话关闭控制通道 |
| Backend health | `GET http://127.0.0.1:28100/health` | 健康检查 |

端口可在 `integration.env` 修改；同一组配置必须保持一致。公网或跨主机部署时，应额外配置防火墙、可信 TLS 证书和 Worker endpoint，本节默认三个服务位于同一主机。

### 4.4.3 输入输出格式

Backend 数据通道上的消息均为含 `type` 字段的 JSON 对象：

- 生命周期：`session.init` → `session.created` → `session.closed`。
- 双工输入：`input.append.input.audio` 为 Base64 裸 `float32` PCM；当前实现为 16 kHz、单声道、本机字节序，不是 WAV 容器。
- 双工视频：`input.append.input.video_frames` 为 Base64 单张 JPEG 数组。
- 轮次图片：Base64 单张 JPEG；轮次视频则是 Base64 完整 MP4 容器，不能与双工 JPEG 帧数组混用。
- 参考音频：Base64 裸 `float32` PCM，可放在 `payload.voice.ref_audio`，也兼容顶层 `ref_audio_base64`；不能传服务端文件路径。
- 文本输出：`response.output.delta(kind=text)`；语音输出：`response.output.delta(kind=audio)`，音频同样为 Base64 裸 PCM。
- LISTEN、结束和指标通过 JSON 事件传递；详细字段以主源码 `tools/server/protocol.*` 和 Demo `docs/backend-protocol/` 为准。

### 4.4.4 集成包和 Demo 侧修改

解压支持包后只有一个顶层目录：

```text
integration-support/
├── README.md
├── integration.env.example
├── start_demo.sh
├── stop_demo.sh
├── SHA256SUMS
├── THIRD_PARTY_NOTICES.md
└── patches/
    └── minicpm-o-demo-backend-keepalive.patch
```

各文件用途：

- `README.md`：独立依赖、配置、启动、协议和排障说明。
- `integration.env.example`：路径、设备组、端口和 Python 模板；复制为本机 `integration.env` 后填写。
- `start_demo.sh`：准备 wrapper、依次启动三个服务、等待健康检查并注册 Worker。
- `stop_demo.sh`：按 Gateway、Worker、Backend 顺序停止脚本记录的进程。
- `patches/minicpm-o-demo-backend-keepalive.patch`：关闭 Worker→Backend 的默认 20 秒 WebSocket ping；首次 C++ 模型初始化可能超过 20 秒，否则会在加载完成前后出现 `keepalive ping timeout`。
- `THIRD_PARTY_NOTICES.md`：官方 Demo 来源、固定提交和补丁范围。
- `SHA256SUMS`：包内支持文件完整性校验。

已验证官方 Demo：

```text
repository: https://github.com/OpenBMB/MiniCPM-o-Demo
commit:    50b0865c819c2f0ca24ec7994e05044e5f39d451
```

除应用上述单行 keepalive 补丁外，不需要修改 Demo 的页面协议或模型代码。路径、设备和端口只写入复现者本机的 `integration.env`，不修改 Demo `config.json`。

### 4.4.5 从干净环境完成一次交互

先定义绝对路径；示例中的占位符必须替换：

```bash
export SUBMISSION_ROOT=/absolute/path/to/submission-package
export SOURCE_DIR="$SUBMISSION_ROOT/llama.cpp-omni"
export SUPPORT_DIR="$SUBMISSION_ROOT/integration-support"
export DEMO_DIR=/absolute/path/to/MiniCPM-o-Demo
export DEMO_VENV=/absolute/path/to/demo-venv
```

解压支持包并校验：

```bash
cd "$SUBMISSION_ROOT"
unzip integration-support.zip
cd "$SUPPORT_DIR"
sha256sum -c SHA256SUMS
```

获取固定版本的官方 Demo 并应用适配补丁：

```bash
git clone https://github.com/OpenBMB/MiniCPM-o-Demo.git "$DEMO_DIR"
git -C "$DEMO_DIR" checkout 50b0865c819c2f0ca24ec7994e05044e5f39d451
git -C "$DEMO_DIR" apply \
  "$SUPPORT_DIR/patches/minicpm-o-demo-backend-keepalive.patch"
```

安装 Gateway/Worker 轻量依赖；远程 C++ Backend 模式不需要在 Demo Python 中加载 PyTorch 模型：

```bash
python3 -m venv "$DEMO_VENV"
"$DEMO_VENV/bin/pip" install -U pip
"$DEMO_VENV/bin/pip" install \
  'fastapi>=0.128' 'uvicorn>=0.40' 'httpx>=0.28' \
  'websockets>=16' python-multipart 'PyYAML>=6' \
  'librosa>=0.10.2' 'soundfile>=0.12.1' \
  'pydantic>=2.11' 'numpy>=2.2' 'markdown>=3.6' 'Pygments>=2.18'
```

创建本机配置：

```bash
cp "$SUPPORT_DIR/integration.env.example" "$SUPPORT_DIR/integration.env"
```

编辑 `integration.env`，至少填写 `SUBMISSION_ROOT`、`SOURCE_DIR`、`RUNTIME_DIR`、`DEMO_DIR`、`MODEL_DIR`、`HOST_MOUNT`、`DEVICE_IDS` 和 `PYTHON`。`HOST_MOUNT` 必须是 Docker 可挂载且同时包含源码与模型的公共绝对路径父目录。

启动全部组件：

```bash
INTEGRATION_CONFIG="$SUPPORT_DIR/integration.env" \
  "$SUPPORT_DIR/start_demo.sh"
```

检查 Worker：

```bash
curl -k https://127.0.0.1:8006/workers
```

响应应包含一个 `status="idle"` 的 Worker。浏览器打开 `https://127.0.0.1:8006/omni` 或 `https://127.0.0.1:8006/audio_duplex`，首次访问接受自签名证书并允许摄像头/麦克风。选择参考音频后点击 Start；成功时页面依次显示 Worker 分配、`session.created`、LISTEN/SPEAK 文本，并播放 Backend 返回的语音。点击 Stop 后会话应返回 `session.closed`，Worker 恢复 `idle`。

停止全部组件：

```bash
INTEGRATION_CONFIG="$SUPPORT_DIR/integration.env" \
  "$SUPPORT_DIR/stop_demo.sh"
```

### 4.4.6 常见错误

- `invalid device: CANN1`：服务只看到一张卡；检查 `DEVICE_IDS` 顺序和 wrapper 暴露的完整双卡设备组。
- `keepalive ping timeout`：Demo 补丁未应用，或 Worker 运行的是另一份源码。
- `port occupied`：旧 Gateway、Worker 或 Backend 未退出；运行 `stop_demo.sh` 后检查 8006、8007、22400、28100。
- Gateway 健康但页面一直排队：`/workers` 没有 `idle` Worker；重新执行启动脚本完成动态注册。
- `session.created` 前断开：首次模型初始化允许约 20–60 秒；查看 Demo `.integration-run/worker.log` 和 `backend.log`。
- 页面不能使用麦克风/摄像头：必须使用 HTTPS，接受证书并重新授予浏览器权限。
- `voice_audio_decode_failed`：参考音频格式错误或错误地传入了文件路径。
- 有文本但无语音：检查 `kind=audio` 下行事件、Token2Wav 日志和浏览器自动播放权限。
- 输出过短或频繁 LISTEN：先检查系统提示、`length_penalty`、麦克风回声和 RMS 门控；原始音频正常而浏览器异常时才修改播放层。

## 4.5 结果说明

### 4.5.1 官方口径声明

本提交明确引用主源码包内的 `evaluation/README.md`，尤其是其中“RTF 口径（速度成绩）”和“上传前自测”。本次结果使用该目录内的官方脚本、字段和有效性检查：

- 输入来自预切分 1 秒 WAV/JPG，不在计时时实时解码 MP4。
- 相邻输入按 1 秒间隔发送。
- 每个输入之间停止并重启 C++ server，重新加载模型，隔离状态。
- 每个语音 turn 去掉首帧和包含 final flush 的尾帧，剩余帧为 Core。
- 单帧计算时间为 `max(VPM, APM) + LLM_prefill + LLM_decode + TTS + token2wav`。
- 主指标为所有合法 Core 帧的 pooled ratio：`Σ compute / Σ audio`。
- 未使用 HTTP wall time、单样本 RTF 算术平均或不同于官方的自定义公式。
- `RTS_MAX_RETRIES=0`，没有通过重跑挑选更快结果。
- `batch_validity` 的 `data_valid`、`realtime_eligible`、`core_sufficient`、`score_eligible` 必须全部为 true。

### 4.5.2 最终测试命令和输入条件

最终验证使用双卡组合，物理设备 `0,1`：

```bash
export DEVICE_IDS=0,1
export RTS_DEVICE_ID=0
export EVAL_CONFIG="$RUNTIME_DIR/eval-910b2.env"

cd "$SOURCE_DIR/evaluation"
./run_eval.sh rts \
  --run-dir output/rts_reproduce_npu01_20260820_final \
  --keep-going
```

测试条件：

| 配置 | 值 |
|---|---|
| 输入类型 | `test_case` 预切分 WAV/JPG |
| 输入数 | 3 |
| 总输入帧 | 80 |
| `RTS_SEND_INTERVAL_S` | 1 |
| `RTS_PAD_BEFORE/AFTER` | 0 / 0 |
| `RTS_MAX_RETRIES` | 0 |
| `RTS_MIN_CORE_FRAMES` | 3 |
| `RTS_ASSIGNMENT_MODE` | `round_robin` |
| `RTS_ROTATION_ROUNDS` | 1（本地双卡单服务自测） |
| Seed | 42 |
| 模型 | F16 GGUF |
| 拓扑 | `CANN0=VPM/APM/T2W`，`CANN1=LLM/TTS` |

输入包括：

1. `tools/omni/assets/test_case/duplex_omni_test_case`，36 帧。
2. 由 `judge-final/assets/video/omni_duplex1.mp4` 生成的 `omni_duplex1_test_case`，35 帧。
3. `tools/omni/assets/test_case/omni_test_case`，9 帧。

第三个输入全程 LISTEN，没有 RTF 样本，但通过数据有效性检查；主 RTF 由前两个输入的合法 Core 帧 pooled 得到。

### 4.5.3 最终结果

官方批量有效性：

```text
data_valid=true
realtime_eligible=true
core_sufficient=true
score_eligible=true
fatal_reasons=[]
realtime_failed_count=0
```

主指标：

| 指标 | 结果 |
|---|---:|
| Core RTF pooled | **0.5191** |
| Core 帧 | 10 |
| Core 音频总时长 | 10000.0 ms |
| Core 计算总时长 | 5191.1 ms |
| Full RTF（参考） | 0.5801 |
| Full 帧 / WAV | 18 / 19 |
| Full 音频总时长 | 17840.0 ms |
| Full 计算总时长 | 10348.5 ms |

Core 阶段分解：

```text
encode          0.1006
llm_prefill     0.0200
llm_decode      0.1611
tts             0.0867
token2wav       0.1506
合计            0.5191
```

每输入结果：

| 输入 | Core 帧 | Core RTF | Full RTF | SPEAK→WAV mean |
|---|---:|---:|---:|---:|
| `duplex_omni_test_case` | 8 | 0.5168 | 0.5595 | 755.2 ms |
| `omni_duplex1_test_case` | 2 | 0.5285 | 0.6242 | 825.8 ms |
| `omni_test_case` | 0 | N/A | N/A | N/A |

本地原始结果目录为：

```text
evaluation/output/rts_reproduce_npu01_20260820_final/
```

运行结果、WAV 和日志不在主源码 ZIP 中；复现者应按本 README 命令重新生成。

### 4.5.4 全量精度回归与公开样例复测

2026-08-20 至 2026-08-21，在同一台 Ascend 910B2 服务器上使用物理设备 `4,6`、CANN `9.1.0-beta.1`、MiniCPM-o 4.5 F16 GGUF 完成三项全量精度回归。评测 CLI 使用官方参数，运行环境保持：

```text
GGML_CANN_WEIGHT_NZ=off
GGML_CANN_ACL_GRAPH=off
GGML_CANN_PREFILL_USE_GRAPH=on
LLAMA_FA_DECODE_MAX_KV=512
EVAL_SEED=42
```

全量结果：

| 任务 | 完整规模 | 实测结果 | 耗时 |
|---|---:|---:|---:|
| Video-MME | 900 视频 / 2700 题 | `1866/2700 = 69.1%`；官方 Overall `69.2%` | 21267.5 s |
| Daily-Omni | 1197 题 | `928/1197 = 77.5%` | 7631.2 s |
| Seed-TTS 中文 | 2020 条 / 2020 WAV | WER `1.022%`；SIM(ASV) `0.709`；ASV 方差 `0.004` | 7572.9 s |

结果校验：

- Video-MME 在补齐虚拟环境中的 `ffmpeg` 和 `ffprobe` 后从头完成全量运行，最终日志无 `No frames extracted`；
- Daily-Omni 1197 条预测全部有效，无失败题重跑。
- Seed-TTS 生成 WAV 数为 `2020/2020`，WER 和 SIM 均基于完整输出打分。
- 本次精度产物位于 `evaluation/output/20260820_144406/`；该目录不在主源码 ZIP 中。

同时对公开素材 `omni_duplex1.mp4` 进行一次双卡复测，得到 Full pooled RTF `0.6031`、Core pooled RTF `0.5100`、SPEAK→WAV 平均 `750.4 ms`、中位数 `713.4 ms`。该公开样例仅有 2 个合法 Core 帧，不满足正式批次的高 Core 帧门槛，因此只用于链路和性能稳定性复核；正式可审计 RTF 仍以 4.5.3 的三案例 pooled `0.5191` 为准。

### 4.5.5 与基线的对照

`evaluation/README.md` 给出的公开单样例 F16 基线 Core RTF 约为 `1.1–1.2`；正式隐藏测试集的基线也在 `1.1` 量级。本次复现的本地三案例 pooled Core RTF 为 `0.5191`。

这两组数字的输入集合不同，因此这里只作为量级对照，不计算或宣称正式加速比。正式加速比应由主办方在相同隐藏输入、相同卡轮换和相同有效性门槛下比较。

本地历史优化配置曾得到约 `Core 0.495 / Full 0.592`，使用的是较早的输入和评测流程，不作为本次最终官方口径结果。最终可审计结果以 `Core 0.5191 / Full 0.5801` 为准。

### 4.5.6 演示素材对应配置

公开演示素材：

```text
evaluation/judge-final/assets/video/omni_duplex1.mp4
```

对应操作：

```bash
cd "$SOURCE_DIR/evaluation"
"$EVAL_PYTHON" judge-final/scripts/make_test_case.py \
  judge-final/assets/video/omni_duplex1.mp4 \
  --out-dir judge-final/assets/test_case \
  --max-duration 120

EVAL_CONFIG="$RUNTIME_DIR/eval-910b2.env" \
  ./run_eval.sh rts --run-dir output/demo-rts --keep-going
```

成功现象：服务健康检查通过；日志显示 `RTS 输入类型: test_case`；产生 SPEAK 文本和 WAV；最终生成 `batch_pooled_report.json`。公开素材仅用于链路演示，不代表正式隐藏测试集。

### 4.5.7 已知问题和尚未覆盖的场景

- 正式隐藏 RTF 输入不可用，本地结果不能替代主办方最终成绩。
- 本地使用双卡单服务，因此 `RTS_DEVICE_IDS` 只启动一个 worker，wrapper 内暴露两张物理卡；正式平台会按实际 TP/PP 拓扑调整 worker 和轮换。
- 只验证 Ascend 910B2 + CANN 9.1。910C/A3、310P、CUDA 和 CPU-only 需要独立构建与精度验证。
- 双工非 final 28-token 窗口约束保证 Core WAV 为 1 秒，但可能略增加首包等待。
- 推测解码词表兼容检查被放宽；组合错误的 target/draft 模型可能产生错误输出，需人工确保词表兼容。
- profiling 会增加 stderr 日志量，极端高频日志场景可能有轻微扰动。
- 最终改动只影响双工 Token2Wav 窗口；最终 HEAD 后已完成官方 RTF 多案例验证，并完成 Video-MME、Daily-Omni 和 Seed-TTS 全量回归，结果见 4.5.4。
- Demo 集成已在官方 Demo 固定提交上验证；上游更新可能改变协议或目录结构，升级时需重新应用并验证 `integration-support.zip` 中的补丁。
- 未提供单独演示录屏文件；4.5.5 给出公开素材和可复现操作。

### 4.5.8 提交文件

```text
README.md
reproduce_910b2.sh
llama.cpp-omni.zip
llama.cpp-omni.zip.sha256
integration-support.zip
```

集成支持包 SHA256：

```text
3d6214a15e309cb49995e54dcb1caaf157d75aa6c9551b026459a93301f74d22  integration-support.zip
```

主源码包由以下命令生成，只包含最终 Git HEAD 已跟踪文件：

```bash
cd "$SOURCE_DIR"
git status --short
git archive \
  --format=zip \
  --prefix=llama.cpp-omni/ \
  --output=../llama.cpp-omni.zip \
  HEAD
```

最终归档信息：

```text
HEAD:   1e06731023a22306ba6973e2b1bee876403ace93
Parent: b06198f4a626da7e56e3735e45e29c4206922c21
SHA256: 81a2088c55f5c225555f0f832100ce1ff6ed4deecaa6a61ca39499e5bc615464
```

主源码包不包含 `.git/`、build、外部模型权重、完整评测数据集、Python venv、下载缓存、运行日志、生成结果或真实凭据。按照 `git archive HEAD` 规则，包内保留上游仓库已跟踪的小型词表测试文件和 `tools/omni/assets/test_case` 测试夹具；它们不是外部模型或正式评测数据集。
