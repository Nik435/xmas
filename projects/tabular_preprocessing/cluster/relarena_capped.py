"""The `relarena` CLI, with TabPFN-Rel OSS registered once more under a smaller context.

TabPFN-Rel OSS (`tabpfn-rel-local-latest`) gives TabPFN 3.5 a context of 200k rows per
estimator; on the 10.6 GB RTX 2080 that runs out of memory on rel-amazon, rel-stack and
rel-hm. The variant registered here differs in the context size only, by default 50k
rows: the `max_rows` our systems and the dfs baseline get, so all predictors see the
same context. The CLI takes no model settings, hence this wrapper.

It also makes every TabPFN fit predict at most PREDICT_ROWS rows at a time (8192, as our
harness): relarena_core can split predictions (`FittedTFM.max_predict_samples`), but TabPFN-Rel
leaves that unset, and predicting the 105k-410k test rows of rel-amazon, rel-stack and rel-hm
at once ran out of GPU memory even with a 20k context.

    python cluster/relarena_capped.py --model tabpfn-rel-local-50k --datasets rel-hm --tasks item-sales
    RELARENA_CONTEXT=100000 python cluster/relarena_capped.py --model tabpfn-rel-local-100k ...
"""

import os
import sys

from relarena.cli import main
from relarena_core.registry import register_model, registry
from relarena_core.tfm import FittedTFM
from tabpfn_rel.model import TabPFNRelLocal20260928Model

CONTEXT = int(os.environ.get("RELARENA_CONTEXT", "50000"))
PREDICT_ROWS = int(os.environ.get("RELARENA_PREDICT_ROWS", "8192"))
BASE = TabPFNRelLocal20260928Model
space = registry._entries[BASE.name].search_space  # the registry has no getter for it

register_model(search_space=type(space)(default_overrides={**space.default_overrides, "subsample_samples": CONTEXT}))(
    type("TabPFNRelLocalCapped", (BASE,), {"name": f"tabpfn-rel-local-{CONTEXT // 1000}k"})
)

_init = FittedTFM.__init__


def _init_chunked(self: FittedTFM, *args: object, **kwargs: object) -> None:
    _init(self, *args, **kwargs)
    self.max_predict_samples = self.max_predict_samples or PREDICT_ROWS


FittedTFM.__init__ = _init_chunked

if __name__ == "__main__":
    sys.exit(main())
