#!/usr/bin/env bash
# Container entrypoint: starts a single-node Ray head and runs the CosyVoice 3.0 Ray Serve API.
# Set SERVE_CONFIG_PATH=/app/serve_config.yaml to deploy declaratively via `serve deploy`.
set -euo pipefail

RAY_PID=""
API_PID=""
CLEANED_UP=0

log() {
    local level="$1"
    shift
    printf '[%s] [%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$level" "$*"
}

detect_cpus() {
    local host_cpus
    host_cpus="$(nproc)"

    # Respect cgroup v2 CPU quota (e.g. Docker --cpus or K8s limits.cpu) when set.
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        local quota period
        read -r quota period < /sys/fs/cgroup/cpu.max || true
        if [ "${quota:-max}" != "max" ] && [[ "${quota:-}" =~ ^[0-9]+$ ]] && [[ "${period:-}" =~ ^[0-9]+$ ]] && [ "$period" -gt 0 ]; then
            local cgroup_cpus=$(( (quota + period - 1) / period ))
            if [ "$cgroup_cpus" -lt 1 ]; then
                cgroup_cpus=1
            fi
            if [ "$cgroup_cpus" -lt "$host_cpus" ]; then
                echo "$cgroup_cpus"
                return 0
            fi
        fi
    fi

    echo "$host_cpus"
}

detect_memory_bytes() {
    local host_bytes
    host_bytes="$(free -b | awk '/^Mem:/{print $2}')"

    # Prefer cgroup v2 memory cap when set below host RAM.
    if [ -r /sys/fs/cgroup/memory.max ]; then
        local cgroup_max
        cgroup_max="$(cat /sys/fs/cgroup/memory.max)"
        if [ "$cgroup_max" != "max" ] && [[ "$cgroup_max" =~ ^[0-9]+$ ]] && [ "$cgroup_max" -lt "$host_bytes" ]; then
            echo "$cgroup_max"
            return 0
        fi
    fi

    # Fallback to cgroup v1 memory limit.
    if [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
        local cgroup_v1
        cgroup_v1="$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)"
        if [[ "$cgroup_v1" =~ ^[0-9]+$ ]] && [ "$cgroup_v1" -gt 0 ] && [ "$cgroup_v1" -lt "$host_bytes" ]; then
            echo "$cgroup_v1"
            return 0
        fi
    fi

    echo "$host_bytes"
}

detect_gpus() {
    if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
        local trimmed
        trimmed="$(printf '%s' "$CUDA_VISIBLE_DEVICES" | tr -d '[:space:]')"
        if [ -z "$trimmed" ] || [ "$trimmed" = "-1" ] || [ "$trimmed" = "NoDevFiles" ]; then
            echo 0
            return 0
        fi
        printf '%s' "$trimmed" | awk -F',' '{n=0; for(i=1;i<=NF;i++) if($i!="") n++; print n}'
        return 0
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local gpu_names
        if gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
            printf '%s\n' "$gpu_names" | sed '/^$/d' | wc -l | tr -d ' '
            return 0
        fi
    fi

    echo 0
}

check_resources() {
    log INFO "Inspecting container resources"

    NUM_CPUS="$(detect_cpus)"
    log INFO "CPUs: ${NUM_CPUS}"

    TOTAL_MEMORY_BYTES="$(detect_memory_bytes)"
    MEMORY_GB="$((TOTAL_MEMORY_BYTES / 1024 / 1024 / 1024))"
    MEMORY_AVAILABLE_GB="$(free -g | awk '/^Mem:/{print $7}')"
    log INFO "Memory: ${MEMORY_AVAILABLE_GB}GB host available / ${MEMORY_GB}GB effective limit"

    NUM_GPUS="$(detect_gpus)"
    if [ "$NUM_GPUS" -gt 0 ]; then
        log INFO "GPUs detected: ${NUM_GPUS}"
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | while read -r line; do
                log INFO "  GPU: ${line}"
            done
        fi
    else
        log WARN "No GPUs detected; running on CPU"
    fi

    DISK_USAGE="$(df -h /app | awk 'NR==2 {print $5}')"
    log INFO "Disk usage (/app): ${DISK_USAGE}"
}

start_ray() {
    local dashboard_host="${RAY_DASHBOARD_HOST:-127.0.0.1}"
    log INFO "Starting single-node Ray head (dashboard=${dashboard_host}:8265)"

    # Allocate 80% of effective memory to Ray and 25% of that to the object store.
    MEMORY_BYTES="$((TOTAL_MEMORY_BYTES * 80 / 100))"
    OBJECT_STORE_MEMORY="$((MEMORY_BYTES / 4))"

    ray start --head \
        --port=6379 \
        --dashboard-host="$dashboard_host" \
        --dashboard-port=8265 \
        --num-cpus="$NUM_CPUS" \
        --num-gpus="$NUM_GPUS" \
        --memory="$MEMORY_BYTES" \
        --object-store-memory="$OBJECT_STORE_MEMORY" \
        --plasma-directory=/tmp \
        --temp-dir=/app/tmp \
        --block &
    RAY_PID=$!

    # Export RAY_ADDRESS so child processes (cosyvoice-serve / serve deploy) attach to THIS
    # cluster instead of spawning a second Ray instance when --temp-dir != /tmp/ray.
    export RAY_ADDRESS="127.0.0.1:6379"

    local timeout=60
    local elapsed=0

    log INFO "Waiting for Ray cluster readiness"
    while ! ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; do
        if ! kill -0 "$RAY_PID" 2>/dev/null; then
            log ERROR "Ray head process exited unexpectedly"
            exit 1
        fi
        if [ "$elapsed" -ge "$timeout" ]; then
            log ERROR "Ray failed to start within ${timeout}s"
            exit 1
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done

    log INFO "Ray cluster is ready"
    ray status --address="$RAY_ADDRESS"
}

start_api() {
    if [ -n "${SERVE_CONFIG_PATH:-}" ]; then
        local dash_timeout=30
        local dash_elapsed=0
        log INFO "Waiting for Ray dashboard HTTP endpoint before serve deploy"
        while ! curl -fsS http://127.0.0.1:8265/api/version >/dev/null 2>&1; do
            if ! kill -0 "$RAY_PID" 2>/dev/null; then
                log ERROR "Ray head process exited before dashboard became ready"
                exit 1
            fi
            if [ "$dash_elapsed" -ge "$dash_timeout" ]; then
                log ERROR "Ray dashboard failed to respond within ${dash_timeout}s"
                exit 1
            fi
            sleep 1
            dash_elapsed=$((dash_elapsed + 1))
        done
        log INFO "Deploying Ray Serve config: ${SERVE_CONFIG_PATH}"
        serve deploy "$SERVE_CONFIG_PATH" --address=http://127.0.0.1:8265
        serve status --address=http://127.0.0.1:8265 || true
        wait "$RAY_PID"
        return $?
    fi

    log INFO "Starting CosyVoice 3.0 Ray Serve API (cosyvoice-serve)"
    # Keep bash as PID 1 so SIGTERM/SIGINT runs cleanup() cleanly on docker stop.
    cosyvoice-serve &
    API_PID=$!
    local rc=0
    wait "$API_PID" || rc=$?
    return "$rc"
}

cleanup() {
    if [ "$CLEANED_UP" -eq 1 ]; then
        return 0
    fi
    CLEANED_UP=1
    log INFO "Stopping API and Ray cluster"
    if [ -n "$API_PID" ] && kill -0 "$API_PID" 2>/dev/null; then
        kill -TERM "$API_PID" 2>/dev/null || true
        wait "$API_PID" 2>/dev/null || true
    fi
    ray stop --force >/dev/null 2>&1 || true
    if [ -n "$RAY_PID" ] && kill -0 "$RAY_PID" 2>/dev/null; then
        wait "$RAY_PID" 2>/dev/null || true
    fi
}

on_signal() {
    cleanup
    exit 0
}

main() {
    if [ "$EUID" -eq 0 ]; then
        log INFO "Ensuring writable bind-mount ownership and dropping root privileges to cosyvoice"
        chown -R cosyvoice:cosyvoice /app/tmp /app/logs /app/data /app/pretrained_models /tmp/cuda_cache /home/cosyvoice 2>/dev/null || true
        exec gosu cosyvoice "$0" "$@"
    fi

    check_resources
    start_ray
    start_api
}

trap on_signal SIGTERM SIGINT
trap cleanup EXIT

main "$@"
