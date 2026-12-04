r"""How long TabPFN takes, and how much GPU memory it needs, by number of columns and rows.

Synthetic data (numbers, a binary target), so it measures cost, not accuracy. Fit and prediction are
timed separately; predictions go in chunks of the harness's PREDICT_ROWS, as in the studies.

    .venv/bin/python cluster/benchmark_tabpfn.py tabpfn_v3_5      # on a GPU node, after sourcing xmas/.env
    sbatch -p ml_gpu-rtx2080 --gres=gpu:1 -c 4 --mem 32000 -t 0-03:00 -o log/benchmark.%j.out \
        --wrap="set -a; source ../../.env; set +a; .venv/bin/python cluster/benchmark_tabpfn.py tabpfn_v3_5"

Writes runs/benchmark_<predictor>.csv.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tabular_preprocessing.inner_loop.harness import _predict
from tabular_preprocessing.outer_loop.config import PREDICTORS

COLUMNS = (30, 90, 460)  # a MAS pipeline, a typical dfs table, dfs on rel-event
TRAIN_ROWS = (10_000, 50_000)  # the current limit, the new one
PREDICT_ROWS = (10_000, 100_000)  # a small and a large validation set


def main(predictor: str) -> None:
    """Time every size for one predictor and write the table."""
    factory = PREDICTORS[predictor]
    rng = np.random.default_rng(0)
    rows = []
    for columns in COLUMNS:
        for train in TRAIN_ROWS:
            x = pd.DataFrame(rng.normal(size=(train + max(PREDICT_ROWS), columns)).astype("float32"))
            y = pd.Series((x.iloc[:, :5].sum(axis=1) + rng.normal(size=len(x)) > 0).astype(int))
            for predict in PREDICT_ROWS:
                row = {"predictor": predictor, "columns": columns, "train_rows": train, "predict_rows": predict}
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    model = factory("classification")
                    model.fit(x.iloc[:train], y.iloc[:train])
                    row["fit_s"] = time.perf_counter() - start
                    start = time.perf_counter()
                    _predict(model, x.iloc[train : train + predict], np.array([0, 1]))
                    row["predict_s"] = time.perf_counter() - start
                    if torch.cuda.is_available():
                        row["gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    row["status"] = "ok"
                except Exception as error:  # e.g. CUDA out of memory: report it, go on with the next size
                    row["status"] = f"{type(error).__name__}: {str(error)[:80]}"
                rows.append(row)
                print({k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    out = Path("runs") / f"benchmark_{predictor}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tabpfn_v3_5")
