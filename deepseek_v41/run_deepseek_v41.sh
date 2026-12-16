#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on 8x L40S (SM89 / Ada) with the community vLLM fork, in Docker.
#
#   ./run_deepseek_v41.sh start    # pull image if needed, start container, wait until ready
#   ./run_deepseek_v41.sh logs     # follow container logs
#   ./run_deepseek_v41.sh status   # container state + /v1/models
#   ./run_deepseek_v41.sh stop     # stop and remove the container
#
# Baseline flags are the ones from the 8x L40S validation report
# (github.com/yhfgyyf/vllm-deepseek-v4-sm89 issue #124): text-only, no speculative
# decoding, no prefix caching. Get this booting first, then try the OPTIONAL block below.
#
# The fork image is treated as unverified: the container gets no proxy variables,
# runs offline (HF_HUB_OFFLINE etc.), mounts only the model directory read-only,
# and cannot gain new privileges. Host firewall rules are not touched.
#
# Every setting can be overridden from the environment, e.g.
#   MODEL_DIR=/mnt/nvme/DeepSeek-V4.1-Flash-1214 PORT=8001 ./run_deepseek_v41.sh start

set -euo pipefail

# ---- settings ---------------------------------------------------------------
# Check the fork's Releases / Packages page for a newer tag before the first pull.
IMAGE="${IMAGE:-ghcr.io/yhfgyyf/vllm-deepseek-v4-sm89:0.28.1rc1-vision11-sm89-sm120-cu130}"
MODEL_DIR="${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}"   # host path of the downloaded checkpoint
NAME="${NAME:-deepseek-v41-flash}"                                # container name
PORT="${PORT:-8000}"                                              # host port
SERVED_NAME="${SERVED_NAME:-deepseek-v4.1-flash}"                 # model name clients send
GPUS="${GPUS:-all}"                                               # "all" or e.g. device=0,1,2,3,4,5,6,7

MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"      # validated value; raise to 131072 once stable
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"            # concurrent sequences per instance
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"   # lower to 2048 if prefill runs out of memory
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"         # load peak is already close to 48 GB; raise with care
READY_TIMEOUT_S="${READY_TIMEOUT_S:-3600}"   # how long "start" waits for /health

MIN_HOST_RAM_GB=256   # Engram tables pin about 189 GiB of host RAM
# -----------------------------------------------------------------------------

die() { echo "ERROR: $*" >&2; exit 1; }

container_exists()  { docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; }
container_running() { docker ps    --format '{{.Names}}' | grep -qx "$NAME"; }

preflight() {
  command -v docker >/dev/null || die "docker not found"
  [ -f "$MODEL_DIR/config.json" ] || die "no config.json in MODEL_DIR=$MODEL_DIR (download the checkpoint first)"

  if command -v nvidia-smi >/dev/null; then
    local n
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
    [ "$n" -ge 8 ] || die "found $n GPUs; this model needs all 8 (TP8)"
  fi

  local ram_gb
  ram_gb=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
  if [ "$ram_gb" -lt "$MIN_HOST_RAM_GB" ]; then
    echo "WARNING: host RAM is ${ram_gb} GB; Engram CPU offload pins ~189 GiB, ${MIN_HOST_RAM_GB} GB or more is recommended" >&2
  fi

  if container_exists; then
    die "container '$NAME' already exists; run '$0 stop' first"
  fi
}

start() {
  preflight

  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

  # The image's entrypoint is "vllm serve": the first argument is the model directory.
  # (If your tag behaves differently, put "vllm serve" in front of /models/model.)
  docker run -d --init \
    --name "$NAME" \
    --gpus "\"$GPUS\"" \
    --ipc=host \
    --ulimit memlock=-1:-1 \
    --security-opt no-new-privileges \
    -p "${PORT}:8000" \
    -v "${MODEL_DIR}:/models/model:ro" \
    -e http_proxy= -e https_proxy= -e HTTP_PROXY= -e HTTPS_PROXY= \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e DO_NOT_TRACK=1 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_USE_V2_MODEL_RUNNER=1 \
    -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e FLASHINFER_CUDA_ARCH_LIST=8.9 \
    -e TORCH_CUDA_ARCH_LIST=8.9 \
    "$IMAGE" \
    /models/model \
    --host 0.0.0.0 --port 8000 \
    --served-model-name "$SERVED_NAME" \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --distributed-executor-backend mp \
    --enable-expert-parallel \
    --moe-backend auto \
    --kv-cache-dtype fp8 \
    --block-size 128 \
    --engram-config '{"cpu_offload":true}' \
    --load-format safetensors \
    --safetensors-load-strategy lazy \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --language-model-only \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --no-enable-prefix-caching \
    >/dev/null

  # OPTIONAL, one at a time, after the baseline boots (not validated on L40S):
  #   prefix caching : replace --no-enable-prefix-caching with --enable-prefix-caching
  #   vision input   : drop --language-model-only, add --limit-mm-per-prompt '{"image":2}'
  #   DSpark         : add --speculative-config (see the fork README; draft must also be TP8)
  #   CED prefill    : add --hf-overrides '{"ced_prefill":true}'  (experimental, approximate)

  echo "container '$NAME' started; loading takes roughly 8-10 minutes. Waiting for /health ..."
  local waited=0
  until curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! container_running; then
      echo "container exited during startup. Last log lines:" >&2
      docker logs --tail 60 "$NAME" >&2 || true
      exit 1
    fi
    if [ "$waited" -ge "$READY_TIMEOUT_S" ]; then
      die "not ready after ${READY_TIMEOUT_S}s; check '$0 logs'"
    fi
    sleep 15; waited=$((waited + 15))
  done

  echo "ready after ~${waited}s: http://127.0.0.1:${PORT}/v1  (model: $SERVED_NAME)"
  echo "KV cache size actually granted:"
  docker logs "$NAME" 2>&1 | grep -iE 'kv cache|max(imum)? concurrency' | tail -5 || true
  check_proxy_env
}

# The container must not know a way out: warn if any proxy variable has a value
# (Docker can inject them from the "proxies" section of ~/.docker/config.json).
check_proxy_env() {
  local leaked
  leaked=$(docker exec "$NAME" env 2>/dev/null | grep -iE '^(https?|all|ftp)_proxy=.+' || true)
  if [ -n "$leaked" ]; then
    echo "WARNING: proxy variables are set inside the container:" >&2
    echo "$leaked" | sed 's/=.*/=<set>/' >&2
  else
    echo "proxy check: no proxy variables set inside the container"
  fi
}

stop() {
  container_exists || { echo "no container named '$NAME'"; return 0; }
  docker stop -t 60 "$NAME" >/dev/null
  docker rm "$NAME" >/dev/null
  echo "stopped and removed '$NAME'"
}

status() {
  docker ps -a --filter "name=^${NAME}$" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
  curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/v1/models" || echo "(API not answering on port ${PORT})"
  echo
  if container_running; then check_proxy_env; fi
  echo
}

case "${1:-start}" in
  start)  start ;;
  stop)   stop ;;
  logs)   docker logs -f --tail 200 "$NAME" ;;
  status) status ;;
  *)      echo "usage: $0 {start|stop|logs|status}"; exit 2 ;;
esac
