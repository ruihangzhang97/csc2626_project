import os
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "PP_MODELS": str(_ROOT / "models"),
    "PP_TRAIN_DATA": str(_ROOT / "data"),
    "PP_OUT": str(_ROOT / "outputs"),
    "PP_BENCH": str(_ROOT / "data/benchmark"),
}


def get(name):
    return os.environ.get(name) or DEFAULTS[name]


MODELS, TRAIN_DATA, OUT, BENCH = (get(k) for k in ("PP_MODELS", "PP_TRAIN_DATA", "PP_OUT", "PP_BENCH"))


def expand(value):
    if not isinstance(value, str):
        return value
    return re.sub(r"\$\{(\w+)\}", lambda m: get(m[1]) if m[1] in DEFAULTS else os.environ.get(m[1], m[0]), value)
