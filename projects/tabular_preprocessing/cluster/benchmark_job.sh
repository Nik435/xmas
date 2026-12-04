#!/bin/bash
#SBATCH -p ml_gpu-rtx2080
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 32000
#SBATCH -t 0-03:00
#SBATCH -o log/benchmark.%j.out
#SBATCH -e log/benchmark.%j.err
#SBATCH -J tabpfn-benchmark
# TabPFN time and GPU memory by columns and rows (cluster/benchmark_tabpfn.py), on one GPU.
# Submit from the project folder:   mkdir -p log && sbatch cluster/benchmark_job.sh [tabpfn_v3_5|tabpfn_v2]
# (Not with sbatch --wrap: the cluster's sbatch wrapper reads the -c of "bash -c" as --cpus-per-task.)
nvidia-smi -L
set -a; source ../../.env; set +a                                  # TABPFN_TOKEN for the gated TabPFN 3.5
export TABPFN_NO_BROWSER=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python cluster/benchmark_tabpfn.py "${1:-tabpfn_v3_5}"
