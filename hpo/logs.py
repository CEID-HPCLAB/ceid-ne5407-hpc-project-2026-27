"""Evaluation record and JSON-lines writer. COMPLETE.

One JSON object per line, one line per evaluation. All figures of the report
are produced from these files.

The writer below is correct for one process writing one file. If several
processes write records, it is part of task T5 to decide how: one file per
process, one writer on rank 0, or something else. Explain your choice.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field

REQUIRED = ("config", "rung", "r", "worker", "t_start", "t_end", "t_read",
            "logloss", "auc")


@dataclass
class EvalRecord:
    scheduler: str              # "sha", "asha", "random"
    search_seed: int
    config_id: int
    config: dict
    rung: int
    r: int                      # training rows used
    worker: int
    t_start: float              # seconds since the start of the search
    t_end: float
    t_read: float               # seconds spent reading data
    logloss: float
    auc: float
    extra: dict = field(default_factory = dict)   # anything else you want to keep

    def to_json(self) -> str:
        d = asdict(self)
        # JSON has no NaN or infinity; store them as null.
        for k in ("logloss", "auc"):
            if not math.isfinite(d[k]):
                d[k] = None
        return json.dumps(d, sort_keys = True)


class JsonlWriter:
    """Append records to a file, one line each, flushed immediately."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok = True)
        self._f = open(path, "a", buffering = 1, encoding = "utf-8")

    def write(self, record: EvalRecord):
        self._f.write(record.to_json() + "\n")
        self._f.flush()

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_jsonl(path):
    """Read a log back as a list of dicts. Checks that required fields exist."""
    out = []
    with open(path, encoding = "utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            missing = [k for k in REQUIRED if k not in d]
            if missing:
                raise ValueError(f"{path}:{n}: missing fields {missing}")
            out.append(d)
    return out
