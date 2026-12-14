#!/bin/bash
#SBATCH -p ml_gpu-rtx2080
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem 64000
#SBATCH -t 1-00:00
#SBATCH -a 1-20
#SBATCH -o log/%x.%A.%a.out
#SBATCH -e log/%x.%A.%a.err
#SBATCH -J relarena-baseline
# A RelArena method as a baseline, with RelArena's own protocol (tune on validation, refit on train +
# validation, score on test): one array job per task of $CONFIG, one CSV per task in
# runs/relarena/<model>/. Tasks already there are skipped, so resubmitting continues. `--compare`
# puts them next to the systems' test scores.
# Submit from the project folder (default: TabPFN-Rel OSS on the tasks of top10_tabpfn35_50k):
#   mkdir -p log && sbatch cluster/relarena_job.sh
#   MODEL=tabpfn-rel-local-latest CONFIG=configs/top10_tabpfn35_50k.yaml sbatch cluster/relarena_job.sh
MODEL="${MODEL:-tabpfn-rel-local-latest}"
CONFIG="${CONFIG:-configs/top10_tabpfn35_50k.yaml}"
echo "Started at $(date) on $(hostname), job $SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID: $MODEL"
nvidia-smi -L 2>/dev/null
export RELBENCH_CACHE_DIR="$(ws_find tabulardata-mas)/relbench"
set -a; source ../../.env; set +a                                  # TABPFN_TOKEN for the TabPFN weights
export TABPFN_NO_BROWSER=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPEC=$(.venv/bin/python -c "import yaml, sys; print(yaml.safe_load(open('$CONFIG'))['tasks'][$SLURM_ARRAY_TASK_ID - 1])")
DATASET=${SPEC%%/*}
TASK=${SPEC#*/}
OUT=runs/relarena/$MODEL
mkdir -p "$OUT"
CSV=$OUT/${DATASET}__${TASK}.csv
if [ -f "$CSV" ]; then echo "$SPEC: done before"; exit 0; fi
.venv/bin/relarena --model "$MODEL" --datasets "$DATASET" --tasks "$TASK" --output "$CSV"
status=$?
[ -f "$CSV" ] || status=1                                          # relarena reports errors but writes no CSV
echo "Finished at $(date) with exit code $status"
exit $status
