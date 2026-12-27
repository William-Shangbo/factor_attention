from pathlib import Path

import numpy as np
from data_preprocessor import StockFoldSplitter

from benchmark.benchmark import load_raw
from benchmark.model import cosine


OUTPUT = Path(__file__).resolve().parent / "results"


def splits():
    return StockFoldSplitter().split(50)


def returns():
    x, y = load_raw()
    np.testing.assert_array_equal(x.index, np.arange(50))
    return x.to_numpy().T, y.to_numpy().T
