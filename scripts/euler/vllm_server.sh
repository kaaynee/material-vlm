# Sourced by the vLLM job scripts: start_vllm <model id> serves the model on
# all GPUs of the job, waits until it is ready, sets VLLM_URL and stops the
# server when the job exits. Tuning via environment variables:
# VLLM_MAX_MODEL_LEN (default 32768), VLLM_GPU_UTIL (0.80, the rest is left for
# SAM 2/3), VLLM_MAX_IMAGES (8), VLLM_ARGS (extra arguments), VLLM_VENV.

start_vllm() {
    local model_id=$1
    local venv="${VLLM_VENV:-$PWD/.venv-vllm}"
    if [ ! -x "$venv/bin/vllm" ]; then
        echo "vLLM not found in $venv: run scripts/euler/setup_vllm.sh first" >&2
        exit 1
    fi
    local gpus port log
    gpus=$(nvidia-smi -L | wc -l)
    port=$((20000 + SLURM_JOB_ID % 10000))
    log="logs/vllm-${SLURM_JOB_ID}.log"
    nvidia-smi --query-gpu=name,memory.total --format=csv
    echo "Serving $model_id on $gpus GPU(s), port $port (log: $log)"

    "$venv/bin/vllm" serve "$model_id" --host 127.0.0.1 --port "$port" \
        --tensor-parallel-size "$gpus" \
        --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" \
        --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.80}" \
        --limit-mm-per-prompt "{\"image\": ${VLLM_MAX_IMAGES:-8}}" \
        ${VLLM_ARGS:-} > "$log" 2>&1 &
    VLLM_PID=$!
    trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

    # Loading a large model can take a while; give up after 40 minutes.
    for _ in $(seq 240); do
        if curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null; then
            break
        fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "vLLM exited during startup:" >&2
            tail -n 40 "$log" >&2
            exit 1
        fi
        sleep 10
    done
    curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null || { echo "vLLM did not start" >&2; exit 1; }
    VLLM_URL="http://127.0.0.1:$port/v1"
    echo "vLLM ready at $VLLM_URL"
}
