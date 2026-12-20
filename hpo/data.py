"""Binary splits and chunked readers. SKELETON: you write the bodies.

Requirements (README, Section 7.4):
  * prepare_data.py parses the CSV once and writes each split as float32 binary;
  * training rows are shuffled once, uniformly, with a fixed seed, without
    loading all of them;
  * resource r means the first r rows of the shuffled training file, read
    sequentially in chunks, with memory that does not grow with r;
  * no worker holds a private copy of a whole split;
  * normalization statistics come from the training rows only;
  * read time is measured separately from compute time.

Suggested on-disk format (you may choose another and justify it):

    data/
      train.f32      rows x 29 float32, row-major, label in column 0, shuffled
      val.f32        500,000 x 29
      test.f32       500,000 x 29
      meta.json      {"n_cols": 29, "rows": {...}, "mean": [...], "std": [...],
                      "seed": ..., "source_sha256": ...}

A file of raw float32 values can be opened with numpy.memmap or read in chunks
with numpy.fromfile(f, dtype = numpy.float32, count = rows * n_cols).
"""

from dataclasses import dataclass
from typing import Iterator

import numpy as np

N_COLS = 29          # label + 28 features


@dataclass(frozen = True)
class SplitInfo:
    path: str
    rows: int
    n_cols: int = N_COLS


def load_meta(data_dir: str) -> dict:
    """Read meta.json: row counts and normalization statistics."""
    raise NotImplementedError


def iter_chunks(split: SplitInfo, r: int, chunk_rows: int) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
    """Yield (x, y, t_read) for the first r rows of `split`, chunk by chunk.

    x has shape (k, 28), y has shape (k,), both float32, k <= chunk_rows.
    t_read is the time spent reading this chunk, in seconds.
    Memory use must not depend on r.
    """
    raise NotImplementedError


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply the training-set statistics. Do this in place if you can.
    """
    raise NotImplementedError