#!/usr/bin/env bash
set -euo pipefail

# Single node with 4 GPUs; sampling settings and asset paths come from each model YAML.
# Use CONFIG when set; otherwise MODEL=all runs the S/B/L/XL presets in sequence.
# Example: CONFIG=configs/ird/ird-s/inference.yaml GPUS_PER_NODE=4 bash run_inference.sh

# Use the active environment unless an explicit environment path is supplied.
python_bin=python
if [[ -n "${IRD_CONDA_ENV:-}" ]]; then
    python_bin="${IRD_CONDA_ENV}/bin/python"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

ARGS=(--prepare-reference)
if [[ -n "${CONFIG:-}" ]]; then
    ARGS+=(--config "${CONFIG}")
else
    ARGS+=(--model "${MODEL:-all}")
fi

# Only explicit path overrides replace YAML values; edit sampling settings in the YAML.
if [[ -n "${WEIGHTS_DIR:-}" ]]; then ARGS+=(--weights-dir "${WEIGHTS_DIR}"); fi
if [[ -n "${VAE_CKPT:-}" ]]; then ARGS+=(--vae-ckpt "${VAE_CKPT}"); fi
if [[ -n "${OUTPUT_DIR:-}" ]]; then ARGS+=(--output-dir "${OUTPUT_DIR}"); fi
if [[ -n "${FID_STATS:-}" ]]; then ARGS+=(--fid-stats "${FID_STATS}"); fi
if [[ -n "${PRC_REFERENCE:-}" ]]; then ARGS+=(--prc-reference "${PRC_REFERENCE}"); fi

exec "${python_bin}" -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${GPUS_PER_NODE}" \
    eval.py "${ARGS[@]}" "$@"
