#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$SCRIPT_DIR}"
SOURCE_DIR="${SOURCE_DIR:-$ROOT_DIR/llama.cpp-omni}"
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT_DIR/runtime-910b2}"
HOST_MOUNT="${HOST_MOUNT:-$(dirname "$ROOT_DIR")}"
IMAGE="${CANN_IMAGE:-quay.io/ascend/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12}"
MODEL_DIR="${MODEL_DIR:-/path/to/MiniCPM-o-4_5-gguf}"
ASSETS_DIR="${ASSETS_DIR:-/path/to/evaluation-assets}"
EVAL_PYTHON="${EVAL_PYTHON:-/path/to/eval-venv/bin/python}"
DEVICE_IDS="${DEVICE_IDS:-0,7}"
RTS_DEVICE_ID="${RTS_DEVICE_ID:-${DEVICE_IDS%%,*}}"
RTS_VIDEO="${RTS_VIDEO:-$SOURCE_DIR/evaluation/judge-final/assets/video/omni_duplex1.mp4}"
TASKS="${TASKS:-rts,tts,daily-omni,videomme}"
DEFAULT_BUILD_JOBS="$(nproc)"
(( DEFAULT_BUILD_JOBS > 64 )) && DEFAULT_BUILD_JOBS=64
BUILD_JOBS="${BUILD_JOBS:-$DEFAULT_BUILD_JOBS}"

usage() {
    printf '%s\n' \
        "Usage: $0 <check|prepare|build|server|smoke|full|all>" \
        "  check    validate paths, image, devices, and assets" \
        "  prepare  generate Docker wrappers and eval config" \
        "  build    build evaluation targets in CANN Docker" \
        "  server   start dual-NPU server on port 28100" \
        "  smoke    run four-task smoke evaluation" \
        "  full     run four-task full evaluation" \
        "  all      check, prepare, build, then smoke"
}

require_path() {
    [[ -e "$1" ]] || { printf 'Missing: %s\n' "$1" >&2; return 1; }
}

check() {
    command -v docker >/dev/null
    command -v npu-smi >/dev/null
    docker image inspect "$IMAGE" >/dev/null
    require_path "$SOURCE_DIR/CMakeLists.txt"
    require_path "$SOURCE_DIR/evaluation/run_all.sh"
    require_path "$MODEL_DIR/MiniCPM-o-4_5-F16.gguf"
    require_path "$MODEL_DIR/tts/MiniCPM-o-4_5-tts-F16.gguf"
    require_path "$ASSETS_DIR/videomme/test-00000-of-00001.parquet"
    require_path "$ASSETS_DIR/videomme/data"
    require_path "$ASSETS_DIR/daily-omni/daily_omni.jsonl"
    require_path "$ASSETS_DIR/seedtts_testset_zh/zh/meta.lst"
    require_path "$ASSETS_DIR/paraformer-zh"
    require_path "$ASSETS_DIR/s3prl"
    require_path "$ASSETS_DIR/Step-Audio-2-mini/token2wav"
    require_path "$EVAL_PYTHON"
    require_path "$RTS_VIDEO"
    printf 'Source: %s\nModel: %s\nAssets: %s\nDevices: %s\nImage: %s\n' \
        "$SOURCE_DIR" "$MODEL_DIR" "$ASSETS_DIR" "$DEVICE_IDS" "$IMAGE"
    npu-smi info | grep -E '^\| [0-7] +910B2' || true
}

prepare() {
    mkdir -p "$RUNTIME_DIR/bin"
    cat > "$RUNTIME_DIR/runtime.env" <<EOF
SOURCE_DIR=$SOURCE_DIR
HOST_MOUNT=$HOST_MOUNT
IMAGE=$IMAGE
DEVICE_IDS=$DEVICE_IDS
EOF
    cat > "$RUNTIME_DIR/bin/cli-wrapper" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
RUNTIME_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$RUNTIME_DIR/runtime.env"
binary_name="$(basename "$0")"
visible_devices="${ASCEND_RT_VISIBLE_DEVICES:-${DEVICE_IDS%%,*}}"
exec docker run --rm -i --privileged --network host \
    -v "$HOST_MOUNT:$HOST_MOUNT" -v /tmp:/tmp \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -e ASCEND_RT_VISIBLE_DEVICES="$visible_devices" \
    -e GGML_CANN_WEIGHT_NZ=off -e GGML_CANN_ACL_GRAPH=off \
    -e GGML_CANN_PREFILL_USE_GRAPH=on -e LLAMA_FA_DECODE_MAX_KV=512 \
    "$IMAGE" bash -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; source /usr/local/Ascend/cann-9.1.0-beta.1/share/info/ascendnpu-ir/bin/set_env.sh; source /usr/local/Ascend/nnal/atb/set_env.sh; cd "$1"; export LD_LIBRARY_PATH="$1/build/bin:$LD_LIBRARY_PATH"; shift; exec "build/bin/$0" "$@"' "$binary_name" "$SOURCE_DIR" "$@"
EOF
    cat > "$RUNTIME_DIR/bin/omni-server-wrapper" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
RUNTIME_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$RUNTIME_DIR/runtime.env"
cidfile="$(mktemp "$RUNTIME_DIR/server.XXXXXX.cid")"
rm -f "$cidfile"
cleanup() {
    if [[ -s "$cidfile" ]]; then
        docker kill "$(cat "$cidfile")" >/dev/null 2>&1 || true
    fi
    rm -f "$cidfile"
}
trap cleanup EXIT
trap 'exit 143' INT TERM
docker run --rm --cidfile "$cidfile" --privileged --network host \
    -v "$HOST_MOUNT:$HOST_MOUNT" -v /tmp:/tmp \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -e ASCEND_RT_VISIBLE_DEVICES="$DEVICE_IDS" \
    -e GGML_CANN_WEIGHT_NZ=off -e GGML_CANN_ACL_GRAPH=off \
    -e GGML_CANN_PREFILL_USE_GRAPH=on -e LLAMA_FA_DECODE_MAX_KV=512 \
    "$IMAGE" bash -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; source /usr/local/Ascend/cann-9.1.0-beta.1/share/info/ascendnpu-ir/bin/set_env.sh; source /usr/local/Ascend/nnal/atb/set_env.sh; umask 000; cd "$1"; export LD_LIBRARY_PATH="$1/build/bin:$LD_LIBRARY_PATH"; shift; exec build/bin/llama-omni-server "$@" --flash-attn on --ctx-size 32768 --parallel 4 --device CANN1' bash "$SOURCE_DIR" "$@" &
client_pid=$!
set +e
wait "$client_pid"
rc=$?
set -e
exit "$rc"
EOF
    chmod +x "$RUNTIME_DIR/bin/cli-wrapper" "$RUNTIME_DIR/bin/omni-server-wrapper"
    for name in llama-omni-eval-cli llama-omni-eval-daily-cli llama-omni-tts-eval; do
        ln -sfn cli-wrapper "$RUNTIME_DIR/bin/$name"
    done
    cat > "$RUNTIME_DIR/eval-910b2.env" <<EOF
MODEL_DIR=$MODEL_DIR
MODEL_LLM=\${MODEL_DIR}/MiniCPM-o-4_5-F16.gguf
RTS_MODEL_LLM=\${MODEL_DIR}/MiniCPM-o-4_5-F16.gguf
TTS_MODEL_PATH=\${MODEL_DIR}/tts/MiniCPM-o-4_5-tts-F16.gguf
LLAMACPP_ROOT=$SOURCE_DIR
EVAL_BIN_DIR=$RUNTIME_DIR/bin
OMNI_SERVER_BIN=$RUNTIME_DIR/bin/omni-server-wrapper
ASCEND_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
EVAL_SEED=42
DEVICE_ENV_VAR=ASCEND_RT_VISIBLE_DEVICES
DEVICE_IDS=$DEVICE_IDS
DEVICE_COUNT=2
RTS_DEVICE_ID=$RTS_DEVICE_ID
SMOKE_VIDEOMME=2
SMOKE_DAILY_OMNI=2
SMOKE_TTS=2
RTS_TEST_CASE_DIR=$SOURCE_DIR/evaluation/judge-final/assets/test_case
RTS_VIDEO=$RTS_VIDEO
RTS_VIDEO_DIR=
RTS_VIDEO_COUNT=0
RTS_DEVICE_IDS=$RTS_DEVICE_ID
RTS_DEVICE_COUNT=1
RTS_BASE_PORT=19060
RTS_ASSIGNMENT_MODE=round_robin
RTS_ROTATION_ROUNDS=1
RTS_SEND_INTERVAL_S=1
RTS_MAX_DURATION=120
RTS_PAD_BEFORE=0
RTS_PAD_AFTER=0
RTS_MODEL_LOAD_SLEEP_S=2
RTS_READY_TIMEOUT_S=300
RTS_MIN_CORE_FRAMES=3
RTS_MAX_RETRIES=0
ASSETS_DIR=$ASSETS_DIR
PARQUET_PATH=\${ASSETS_DIR}/videomme/test-00000-of-00001.parquet
VIDEO_DATA_DIR=\${ASSETS_DIR}/videomme/data
DATASET_DIR=\${ASSETS_DIR}/daily-omni
ANNOTATION_PATH=\${DATASET_DIR}/daily_omni.jsonl
EVAL_DATA_PATH=\${ASSETS_DIR}/seedtts_testset_zh/zh
EVAL_META_PATH=\${EVAL_DATA_PATH}/meta.lst
PARAFORMER_MODEL=\${ASSETS_DIR}/paraformer-zh
SPEAKER_CKPT=\${ASSETS_DIR}/wavlm_large_finetune.pth
S3PRL_REPO=\${ASSETS_DIR}/s3prl
WAVLM_LARGE_PT=\${ASSETS_DIR}/wavlm_large.pt
ONNX_MODEL_DIR=\${ASSETS_DIR}/Step-Audio-2-mini/token2wav
EVAL_PYTHON=$EVAL_PYTHON
RTS_PYTHON=$EVAL_PYTHON
RUNNER_PYTHON=$EVAL_PYTHON
CTX_SIZE=40960
GGML_CANN_WEIGHT_NZ=off
GGML_CANN_ACL_GRAPH=off
GGML_CANN_PREFILL_USE_GRAPH=on
LLAMA_FA_DECODE_MAX_KV=512
CPP_NGL=999
T2W_DEVICE=gpu:0
TTS_DEVICE=cpu
WER_DEVICE=cpu
SIM_DEVICE=cpu
EOF
    printf 'Generated: %s\n' "$RUNTIME_DIR/eval-910b2.env"
}

build() {
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$HOST_MOUNT:$HOST_MOUNT" \
        "$IMAGE" bash -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; cmake -S "$1" -B "$1/build" -DGGML_CANN=ON -DGGML_CCACHE=OFF -DUSE_ACL_GRAPH=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DSOC_TYPE=Ascend910B -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--allow-shlib-undefined; cmake --build "$1/build" --target llama-omni-server llama-omni-eval-cli llama-omni-eval-daily-cli llama-omni-tts-eval -j "$2"' bash "$SOURCE_DIR" "$BUILD_JOBS"
}

run_eval() {
    prepare
    EVAL_CONFIG="$RUNTIME_DIR/eval-910b2.env" "$SOURCE_DIR/evaluation/run_all.sh" \
        --tasks "$TASKS" --no-build --keep-going "$@"
}

command="${1:-}"
case "$command" in
    check) check ;;
    prepare) prepare ;;
    build) check; prepare; build ;;
    server) check; prepare; exec "$RUNTIME_DIR/bin/omni-server-wrapper" -m "$MODEL_DIR/MiniCPM-o-4_5-F16.gguf" -ngl 99 --host 0.0.0.0 --port 28100 ;;
    smoke) check; run_eval --smoke 2 ;;
    full) check; run_eval --full ;;
    all) check; prepare; build; run_eval --smoke 2 ;;
    *) usage; exit 2 ;;
esac
