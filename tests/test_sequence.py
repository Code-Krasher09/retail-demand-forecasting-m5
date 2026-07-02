import numpy as np
import pandas as pd

from src.data.sequence import M5SequenceDataset


def test_sequence_dataset():
    data = pd.DataFrame(
        {
            "id": ["item1"] * 10 + ["item2"] * 10,
            "demand": np.arange(20),
            "price": np.arange(20) * 2.0,
            "date": pd.date_range("2020-01-01", periods=20),
        }
    )

    dataset = M5SequenceDataset(
        data, features=["demand", "price"], target="demand", seq_len=3, horizon=1
    )

    assert len(dataset) == 14

    x, y = dataset[0]
    assert x.shape == (3, 2)
    assert y.shape == (1,)
    assert y.item() == 3.0
    assert x[0, 0].item() == 0.0
    assert x[0, 1].item() == 0.0
