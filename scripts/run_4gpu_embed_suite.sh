#!/usr/bin/env bash
# Parallel 4-GPU runner for the Split-JEPA Embedding Benchmark Suite.
# Launches Tracks 1–4 concurrently pinned to GPUs 0–3 via CUDA_VISIBLE_DEVICES,
# tracks all 4 PIDs, measures true per-GPU wall-clock durations, and exits
# non-zero if any track fails.

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export USE_HUB_KERNELS=0
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

echo "=================================================================="
echo "Split-JEPA 4-GPU Parallel Embedding Suite"
echo "Root: $(pwd)"
echo "Host: $(hostname) | Started: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "=================================================================="

# 1. Sanity-check GPUs & PyTorch CUDA runtime
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
    echo "ERROR: nvidia-smi not found" >&2
    exit 1
fi

GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [ "${GPU_COUNT:-0}" -lt 4 ]; then
    echo "ERROR: Expected at least 4 GPUs, found ${GPU_COUNT:-0}" >&2
    exit 1
fi

python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not available in PyTorch"
n = torch.cuda.device_count()
assert n >= 4, f"Expected >= 4 CUDA devices, got {n}"
for i in range(4):
    x = torch.randn(32, 32, device=f"cuda:{i}", dtype=torch.bfloat16)
    _ = (x @ x).sum().item()
print(f"CUDA sanity OK: {n} GPUs verified ({torch.cuda.get_device_name(0)}) | PyTorch {torch.__version__}")
PY
if [ $? -ne 0 ]; then
    echo "ERROR: PyTorch CUDA sanity check failed" >&2
    exit 1
fi

# 2. Install required Python packages if missing
MISSING_PKGS="$(python3 - <<'PY'
import importlib.util

required = [
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("safetensors", "safetensors"),
    ("matplotlib", "matplotlib"),
    ("sklearn", "scikit-learn"),
]
missing = [pkg for mod, pkg in required if importlib.util.find_spec(mod) is None]
print(" ".join(missing))
PY
)"

if [ -n "$MISSING_PKGS" ]; then
    echo "Installing missing Python packages: $MISSING_PKGS"
    python3 -m pip install --no-cache-dir -q $MISSING_PKGS
    if [ $? -ne 0 ]; then
        echo "ERROR: pip install failed for: $MISSING_PKGS" >&2
        exit 1
    fi
else
    echo "All required Python packages already installed (transformers, datasets, safetensors, matplotlib, scikit-learn)."
fi

# 3. Define the 4 concurrent GPU tracks
GPUS=(0 1 2 3)
TRACK_NAMES=(
    "Track 1: Lean4 JEPA"
    "Track 2: MTEB Code JEPA"
    "Track 3: BRIGHT JEPA"
    "Track 4: MTEB SciFact Geometry"
)
SCRIPTS=(
    "scripts/embed_track1_lean4_jepa.py"
    "scripts/embed_track2_mteb_code_jepa.py"
    "scripts/embed_track3_bright_jepa.py"
    "scripts/embed_track4_mteb_scifact_geometry.py"
)
LOGS=(
    "artifacts/embed_track1_lean4/run.log"
    "artifacts/embed_track2_mteb_code/run.log"
    "artifacts/embed_track3_bright/run.log"
    "artifacts/embed_track4_mteb_scifact/run.log"
)

for i in "${!SCRIPTS[@]}"; do
    if [ ! -f "${SCRIPTS[$i]}" ]; then
        echo "ERROR: Missing track script: ${SCRIPTS[$i]}" >&2
        exit 1
    fi
    mkdir -p "$(dirname "${LOGS[$i]}")"
done

META_DIR="$(mktemp -d)"
trap 'rm -rf "$META_DIR"' EXIT

SUITE_START="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"

# 4. Launch all 4 tracks concurrently pinned to GPUs 0, 1, 2, 3
PIDS=()
for i in "${!GPUS[@]}"; do
    gpu="${GPUS[$i]}"
    script="${SCRIPTS[$i]}"
    log="${LOGS[$i]}"
    meta="${META_DIR}/gpu${gpu}.meta"

    (
        t0="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
        CUDA_VISIBLE_DEVICES="$gpu" python3 -u "$script" > "$log" 2>&1
        rc=$?
        t1="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
        elapsed="$(python3 -c "print(f'{float(${t1}) - float(${t0}):.2f}')")"
        printf "%d %s\n" "$rc" "$elapsed" > "$meta"
        exit "$rc"
    ) &
    pid=$!
    PIDS+=("$pid")
    echo "[LAUNCH] GPU ${gpu} | PID ${pid} | ${TRACK_NAMES[$i]} -> ${log}"
done

echo "All 4 tracks launched concurrently. Waiting for completion..."

# 5. Wait cleanly for all 4 PIDs and collect exact exit codes + wall-clock times
EXIT_CODES=()
ELAPSED_TIMES=()
ANY_FAILED=0

for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    gpu="${GPUS[$i]}"
    meta="${META_DIR}/gpu${gpu}.meta"

    rc=0
    wait "$pid" || rc=$?

    elapsed="N/A"
    if [ -f "$meta" ]; then
        read -r meta_rc elapsed < "$meta" || true
        if [ -n "${meta_rc:-}" ]; then
            rc="$meta_rc"
        fi
    fi

    EXIT_CODES+=("$rc")
    ELAPSED_TIMES+=("$elapsed")
    if [ "$rc" -ne 0 ]; then
        ANY_FAILED=1
    fi
done

SUITE_END="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
SUITE_ELAPSED="$(python3 -c "print(f'{float(${SUITE_END}) - float(${SUITE_START}):.2f}')")"

# 6. Print per-GPU summary table
echo ""
echo "=================================================================="
echo "4-GPU Embedding Suite Summary (Total Wall-Clock: ${SUITE_ELAPSED}s)"
echo "=================================================================="
printf "%-6s %-32s %-8s %-12s %s\n" "GPU" "Track" "Exit" "Wall-Clock" "Log"
printf "%-6s %-32s %-8s %-12s %s\n" "------" "--------------------------------" "--------" "------------" "---"
for i in "${!GPUS[@]}"; do
    printf "GPU %-2s %-32s %-8s %-12s %s\n" \
        "${GPUS[$i]}" \
        "${TRACK_NAMES[$i]}" \
        "${EXIT_CODES[$i]}" \
        "${ELAPSED_TIMES[$i]}s" \
        "${LOGS[$i]}"
done
echo "=================================================================="

if [ "$ANY_FAILED" -ne 0 ]; then
    echo "FAILURE: One or more tracks exited non-zero." >&2
    for i in "${!GPUS[@]}"; do
        if [ "${EXIT_CODES[$i]}" -ne 0 ]; then
            echo "--- Tail of ${LOGS[$i]} (GPU ${GPUS[$i]}, rc=${EXIT_CODES[$i]}) ---" >&2
            tail -n 30 "${LOGS[$i]}" >&2 || true
        fi
    done
    exit 1
fi

echo "SUCCESS: All 4 GPU tracks completed with exit code 0."
exit 0
