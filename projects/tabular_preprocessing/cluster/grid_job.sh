#!/bin/bash
#SBATCH -p gki_cpu-cascadelake          # partition (queue); for tabpfn_v2 a GPU: -p ml_gpu-rtx2080 --gres=gpu:1
#SBATCH --mem 64000                    # memory (64 GB: rel-event is big)
#SBATCH -t 1-00:00                     # time (D-HH:MM)
#SBATCH -c 4                           # number of cores
#SBATCH -a 1-82%20                     # array: one architecture per job (start_grid.sh sets it per study)
#SBATCH --requeue                      # restart a job whose node fails; it continues where it stopped
#SBATCH --signal=B:USR1@900            # 15 min before the time limit: requeue itself (see below)
#SBATCH -o log/%x.%A.%a.out            # STDOUT (the folder log must exist)
#SBATCH -e log/%x.%A.%a.err            # STDERR
#SBATCH -J mas-grid81                  # job name
# One part of a grid study ($CONFIG, configs/grid81.yaml by default). Start everything with cluster/start_grid.sh;
# it submits this script three ways:
#   (no argument)  array jobs 1-N: one architecture each, then its test scores (no LLM)
#   baselines      identity, entity_table and dfs on every task (no LLM), alongside the architectures
#   report         after all of them: merge, summary, effects, comparison
# Longer than the time limit: shortly before it, an architecture job puts itself back into the queue
# (at most MAX_RESTARTS times, default 3: 4 days) and the next start continues with the runs it has
# not done; only the run in progress at the limit starts over.
echo "Started at $(date) on $(hostname), job $SLURM_JOB_ID ($SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID) ${1:-architecture}"
nvidia-smi -L 2>/dev/null                                          # the GPU, if the job has one
export RELBENCH_CACHE_DIR="$(ws_find tabulardata-mas)/relbench"   # data in the workspace jehled-tabulardata-mas
set -a; source ../../.env; set +a                                  # XMAS_BASE_URL, XMAS_API_KEY, TABPFN_TOKEN (xmas/.env)
export TABPFN_NO_BROWSER=1                                       # a job cannot log in through a browser: TABPFN_TOKEN instead
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True             # GPU: less memory lost to fragmentation
export PYTHONFAULTHANDLER=1                                        # on a crash (segfault), print where it happened
CONFIG="${CONFIG:-configs/grid81.yaml}"                           # set by cluster/start_grid.sh
SHARDS="${SHARDS:-82}"                                            # the study's architectures, likewise
RUN=".venv/bin/python -m tabular_preprocessing.outer_loop $CONFIG"
MAX_RESTARTS="${MAX_RESTARTS:-3}"
requeue() {
    if [[ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_RESTARTS" ]]; then
        echo "Time limit near at $(date): back into the queue (restart $((${SLURM_RESTART_COUNT:-0} + 1)) of $MAX_RESTARTS)"
        scontrol requeue "$SLURM_JOB_ID"
        wait                                                       # the run goes on until SLURM ends the job
    else
        echo "Time limit near at $(date), and $MAX_RESTARTS restarts are used up: not requeued"
    fi
}
case "$1" in
    baselines)
        $RUN --baselines
        status=$?
        ;;
    report)
        $RUN --merge
        $RUN --summary
        $RUN --effects
        $RUN --compare
        status=$?
        ;;
    *)
        trap requeue USR1
        # a hung run (75, see run_timeout_hours) or a crash (139 segfault, 134 abort) starts the shard
        # again; it keeps its finished runs, so only the broken run and the ones after it run again
        for attempt in 1 2 3; do
            $RUN --shard $SLURM_ARRAY_TASK_ID/$SHARDS &               # in the background, so the trap fires at once
            wait $!
            status=$?
            [[ $status -eq 75 || $status -eq 139 || $status -eq 134 ]] || break
            echo "Attempt $attempt ended with exit code $status at $(date); starting again"
        done
        if [ $status -eq 0 ]; then                                 # the trial is complete: its test scores
            $RUN --shard $SLURM_ARRAY_TASK_ID/$SHARDS --final 1
            status=$?
        fi
        ;;
esac
echo "Finished at $(date) with exit code $status"
exit $status                                                       # so sacct shows FAILED when Python crashed
