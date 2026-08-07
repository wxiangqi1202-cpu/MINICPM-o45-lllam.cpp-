#!/bin/bash
# msprof profiling script for omni-server
# Usage: docker exec omni-spec bash /workspace/MINICPM-llama/tests/run_msprof.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.1.0-beta.1/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export LD_LIBRARY_PATH=/workspace/MINICPM-llama/llama.cpp-omni/build/bin:$LD_LIBRARY_PATH
export GGML_CANN_WEIGHT_NZ=off
export GGML_CANN_ACL_GRAPH=off
export GGML_CANN_PREFILL_USE_GRAPH=on
cd /workspace/MINICPM-llama/llama.cpp-omni

PROF_OUT=/workspace/MINICPM-llama/prof_data
mkdir -p $PROF_OUT

# msprof: delay 20s (wait for model load), duration 30s (capture hot-start inference)
msprof \
  --output=$PROF_OUT \
  --delay=20 \
  --duration=30 \
  --ai-core=on \
  --task-time=on \
  --aic-metrics=PipeUtilization \
  --storage-limit=4096MB \
  /workspace/MINICPM-llama/llama.cpp-omni/build/bin/llama-omni-server \
    -m /workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf \
    -md /workspace/MINICPM-llama/MiniCPM-o-4_5-gguf/DFlash-Qwen3-8B-F16.gguf \
    -ngl 99 -ngld 99 -fa 1 \
    --spec-draft-n-max 1 --spec-type draft-simple \
    --no-spec-draft-backend-sampling \
    --host 0.0.0.0 --port 28099 -c 8192 -np 4 --device CANN1
