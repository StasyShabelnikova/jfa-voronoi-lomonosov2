#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
module load cuda/10.1 2>/dev/null || true
printf 'Building CPU/OpenMP...\n'
g++ -O3 -std=c++11 -Wall -Wextra -fopenmp jfa_cpu.cpp -o jfa_cpu
printf 'Building CUDA for Tesla K40s (sm_35)...\n'
nvcc -O3 -std=c++11 -arch=sm_35 jfa_cuda.cu -o jfa_cuda
printf 'Build succeeded.\n'
