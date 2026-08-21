# MiniCPM-o Demo Integration Support

本目录把 Ascend 双 NPU `llama-omni-server` 接入官方 MiniCPM-o Demo。它不包含模型、Demo 仓库、C++ 源码或构建产物。

## 组件与数据流

```text
Browser
  HTTPS pages / WSS /v1/realtime
Gateway (:8006 public, :8007 registry)
  HTTP health / WebSocket forwarding
Worker (:22400)
  WebSocket /backend + HTTP session close
llama-omni-server (:28100)
  CANN0 = VPM/APM/Token2Wav
  CANN1 = LLM/TTS
```

启动顺序固定为 Backend → Worker → Gateway → Worker registration。Gateway 和 Worker 不加载模型；首次浏览器会话通过 `/backend` 初始化 Omni、TTS 和 Token2Wav。

## 文件用途

- `README.md`：独立依赖、配置、启动、协议和排障说明。
- `integration.env.example`：路径、设备、端口和 Python 配置模板。
- `start_demo.sh`：生成运行 wrapper（如缺失），启动三个服务、等待健康检查并注册 Worker。
- `stop_demo.sh`：按 Gateway、Worker、Backend 顺序停止由启动脚本记录的进程。
- `patches/minicpm-o-demo-backend-keepalive.patch`：关闭 Worker→Backend WebSocket 的 20 秒 ping；首次 C++ 模型初始化可能超过 20 秒。
- `THIRD_PARTY_NOTICES.md`：官方 Demo 来源、固定提交和补丁说明。
- `SHA256SUMS`：上述支持文件的完整性校验。

## 前置条件

1. 已按外层 README 解压并构建 `llama.cpp-omni`。
2. 外层提交目录包含 `reproduce_910b2.sh`。
3. 模型目录符合外层 README 的 F16 GGUF 布局。
4. Docker、Ascend 驱动、`npu-smi`、Python 3.10+、Git、curl 和 `ss` 可用。
5. 所选两张 Ascend 910B2 空闲，端口 28100、22400、8006、8007 未占用。

创建只用于 Gateway/Worker 的轻量 Python 环境：

```bash
python3 -m venv /absolute/path/to/demo-venv
/absolute/path/to/demo-venv/bin/pip install -U pip
/absolute/path/to/demo-venv/bin/pip install \
  'fastapi>=0.128' 'uvicorn>=0.40' 'httpx>=0.28' \
  'websockets>=16' python-multipart 'PyYAML>=6' \
  'librosa>=0.10.2' 'soundfile>=0.12.1' \
  'pydantic>=2.11' 'numpy>=2.2' 'markdown>=3.6' 'Pygments>=2.18'
```

## 获取并适配官方 Demo

使用已验证提交：

```bash
git clone https://github.com/OpenBMB/MiniCPM-o-Demo.git /absolute/path/to/MiniCPM-o-Demo
git -C /absolute/path/to/MiniCPM-o-Demo checkout 50b0865c819c2f0ca24ec7994e05044e5f39d451
git -C /absolute/path/to/MiniCPM-o-Demo apply \
  /absolute/path/to/integration-support/patches/minicpm-o-demo-backend-keepalive.patch
```

补丁只改变 Demo 内部 Worker→Backend 连接的 keepalive，不修改页面协议和模型参数。不应用时，首次模型加载超过 20 秒可能出现 `keepalive ping timeout`，页面会在模型刚加载完成时断开。

## 配置

```bash
cp integration.env.example integration.env
```

编辑 `integration.env`：

- `SUBMISSION_ROOT`：外层提交目录，包含 README、源码 ZIP 和 `reproduce_910b2.sh`。
- `SOURCE_DIR`：解压并构建后的 `llama.cpp-omni` 根目录。
- `RUNTIME_DIR`：wrapper、PID 和运行配置目录。
- `DEMO_DIR`：固定提交并已应用补丁的官方 Demo 根目录。
- `MODEL_DIR`：F16 GGUF 根目录。
- `HOST_MOUNT`：Docker 可挂载且同时包含源码和模型的公共绝对路径父目录。
- `DEVICE_IDS`：双卡物理编号，顺序为媒体/T2W 卡、LLM/TTS 卡。
- `PYTHON`：上面轻量虚拟环境的 Python 绝对路径。
- 四个端口可修改，但必须彼此不同且保持空闲。

此文件由复现者本机创建，不放入 ZIP，也不得写入凭据。

## 启动与交互

```bash
INTEGRATION_CONFIG=/absolute/path/to/integration.env \
  /absolute/path/to/integration-support/start_demo.sh
```

脚本成功后显示：

```text
Backend ready: http://127.0.0.1:28100/health
Worker ready: http://127.0.0.1:22400/health
Gateway ready: https://127.0.0.1:8006/health
MiniCPM-o Demo ready
```

验证 Worker 已注册：

```bash
curl -k https://127.0.0.1:8006/workers
```

响应应包含一个 `status: "idle"`、`gpu_group: "ascend-dual-npu"` 的 Worker。

浏览器打开：

```text
https://127.0.0.1:8006/omni
https://127.0.0.1:8006/audio_duplex
```

首次访问接受自签名证书；允许摄像头和麦克风。选择预设或参考音频，点击 Start：

1. Browser 连接 `WSS /v1/realtime?mode=video` 或 `?mode=audio`。
2. Gateway 分配 Worker，返回 `session.queue_done`。
3. Browser 发送 `session.init`；Backend 首次加载模型并返回 `session.created`。
4. Browser 按时间片发送 `input.append`。
5. Backend 返回文本、音频或 LISTEN delta；页面显示文本并播放语音。
6. 点击 Stop，Gateway/Worker 调用 `POST /sessions/{session_id}/close`。

结束全部服务：

```bash
INTEGRATION_CONFIG=/absolute/path/to/integration.env \
  /absolute/path/to/integration-support/stop_demo.sh
```

## 地址、协议与格式

| 链路 | 地址或接口 | 协议 |
|---|---|---|
| Browser→Gateway | `https://HOST:8006/omni`、`/audio_duplex` | HTTPS |
| Browser→Gateway | `/v1/realtime?mode=video|audio|chat` | WSS + JSON |
| Gateway registry | `http://127.0.0.1:8007/internal/workers/{id}` | HTTP PUT |
| Gateway→Worker | `http://127.0.0.1:22400/health`、`/v1/worker/duplex` | HTTP/WS |
| Worker→Backend | `ws://127.0.0.1:28100/backend` | WS + JSON |
| Session close | `http://127.0.0.1:28100/sessions/{id}/close` | HTTP POST |
| Backend health | `http://127.0.0.1:28100/health` | HTTP GET |

媒体契约：

- 双工音频、参考音频和输出音频：Base64 裸 `float32` PCM；当前实现为 16 kHz、单声道、本机字节序，不是 WAV 容器。
- 双工视频：`video_frames` 中的 Base64 单张 JPEG 数组。
- 轮次图片：Base64 单张 JPEG。
- 轮次视频：Base64 完整 MP4 容器，与双工 JPEG 帧数组不同。
- 文本和控制：UTF-8 JSON；主要事件为 `session.init`、`input.append`、`response.output.delta`、`response.done`、`session.closed`。

## 常见错误

- `invalid device: CANN1`：wrapper 未暴露完整双卡设备组，检查 `DEVICE_IDS` 顺序和 `ASCEND_RT_VISIBLE_DEVICES`。
- `keepalive ping timeout`：未应用 Demo 补丁，或 Worker 使用了另一份 Demo 源码。
- `port occupied`：停止旧 Gateway、Worker、Backend 或修改配置端口。
- Gateway 健康但页面排队：检查 `/workers` 是否有 `idle` Worker，并重新执行启动脚本注册。
- `session.created` 前断开：查看 `.integration-run/worker.log` 和 `backend.log`；首次加载允许约 20–60 秒。
- 页面无麦克风/摄像头权限：必须使用 HTTPS，并接受证书后重新授权。
- `voice_audio_decode_failed`：参考音频必须按协议传 Base64 裸 float32 PCM，不能传服务端文件路径。
- 有文本但无声音：检查 `response.output.delta(kind=audio)`、Token2Wav 日志和浏览器自动播放权限。
- 输出过短或频繁 LISTEN：先检查页面的系统提示、`length_penalty`、麦克风回声和语音门控；不要先修改播放器。

完整 Backend 协议定义位于主源码包的 `tools/server/protocol.*` 和官方 Demo 的 `docs/backend-protocol/`。
