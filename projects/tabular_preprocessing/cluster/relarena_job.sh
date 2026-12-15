#!/bin/bash
#SBATCH -p ml_gpu-rtx2080
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 96000
#SBATCH -t 1-00:00
#SBATCH -a 1-20
#SBATCH -o log/%x.%A.%a.out
#SBATCH -e log/%x.%A.%a.err
#SBATCH -J relarena-baseline
# A RelArena method as a baseline, with RelArena's own protocol (tune on validation, refit on train +
# validation, score on test): one array job per task of $CONFIG, one CSV per task in
# runs/relarena/<model>/. Tasks already there are skipped, so resubmitting continues. `--compare`
# puts them next to the systems' test scores.
# Default: TabPFN-Rel OSS with a 50k-row context (the max_rows of our systems and dfs; its own 200k
# runs out of GPU memory on rel-amazon, rel-stack and rel-hm), see cluster/relarena_capped.py.
# Submit from the project folder:
#   mkdir -p log && sbatch cluster/relarena_job.sh
#   MODEL=tabpfn-rel-local-latest CONFIG=configs/top10_tabpfn35_50k.yaml sbatch cluster/relarena_job.sh
MODEL="${MODEL:-tabpfn-rel-local-50k}"
CONFIG="${CONFIG:-configs/top10_tabpfn35_50k.yaml}"
echo "Started at $(date) on $(hostname), job $SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID: $MODEL"
nvidia-smi -L 2>/dev/null
export RELBENCH_CACHE_DIR="$(ws_find tabulardata-mas)/relbench"
set -a; source ../../.env; set +a                                  # TABPFN_TOKEN for the TabPFN weights
export TABPFN_NO_BROWSER=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TABPFN_MAX_BATCHED_TEST_ROWS=8192 TABPFN_MAX_REGRESSOR_PREDICT_ROWS=8192   # rows predicted at once, as our harness
[[ $MODEL =~ ^tabpfn-rel-local-([0-9]+)k$ ]] && export RELARENA_CONTEXT=$((BASH_REMATCH[1] * 1000))
SPEC=$(.venv/bin/python -c "import yaml, sys; print(yaml.safe_load(open('$CONFIG'))['tasks'][$SLURM_ARRAY_TASK_ID - 1])")
DATASET=${SPEC%%/*}
TASK=${SPEC#*/}
OUT=runs/relarena/$MODEL
mkdir -p "$OUT"
CSV=$OUT/${DATASET}__${TASK}.csv
if [ -f "$CSV" ]; then echo "$SPEC: done before"; exit 0; fi
.venv/bin/python cluster/relarena_capped.py --model "$MODEL" --datasets "$DATASET" --tasks "$TASK" --output "$CSV"
status=$?
[ -f "$CSV" ] || status=1                                          # relarena reports errors but writes no CSV
echo "Finished at $(date) with exit code $status"
exit $status
