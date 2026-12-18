"""Purged and embargoed walk-forward cross-validation splits."""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd


def purged_walk_forward_splits(
    unique_dates: pd.DatetimeIndex | np.ndarray,
    train_len: int,
    test_len: int,
    purge: int,
    embargo: int,
) -> Iterator[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield rolling (train_dates, test_dates) with strict purge and embargo buffers.

    For a forward return horizon of h days and execution lag of l days:
      - `purge >= h + l` drops the last `purge` training dates so training labels end
        strictly before `test_start`.
      - `embargo` skips `embargo` dates after `test_end` before advancing.
    """
    dates = pd.DatetimeIndex(sorted(pd.unique(unique_dates)))
    n = len(dates)
    cursor = train_len + purge

    while cursor < n:
        train_end = cursor - purge
        train_start = max(0, train_end - train_len)
        test_start = cursor
        test_end = min(n, cursor + test_len)

        if test_end <= test_start or train_end <= train_start:
            break

        yield dates[train_start:train_end], dates[test_start:test_end]
        cursor += test_len + embargo
