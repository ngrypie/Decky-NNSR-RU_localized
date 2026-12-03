#!/usr/bin/env bash
export ROCM_HOME=/opt/rocm-7.2.1
export PATH="${ROCM_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_HOME}/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/mnt/d/Bazzite-NPU:${PYTHONPATH:-}"
source ${HOME}/.venvs/autosr-rocm/bin/activate
