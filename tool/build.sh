#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$script_dir"

if [[ -f main.cpp ]]; then
  g++ -O3 -std=c++17 -fopenmp -pthread main.cpp -o treebuild_cpu
fi
if [[ -f gpu.cu ]] && command -v nvcc >/dev/null 2>&1; then
  nvcc -O3 -std=c++17 -gencode=arch=compute_80,code=sm_80 \
    -gencode=arch=compute_80,code=compute_80 \
    -Xcompiler=-fopenmp,-pthread main.cpp gpu.cu -DNBB_CUDA -o treebuild_gpu
fi
