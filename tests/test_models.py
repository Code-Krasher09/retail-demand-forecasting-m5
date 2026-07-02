import numpy as np

from src.models.baselines import LastValueModel, MovingAverageModel, SeasonalNaiveModel
from src.models.statistical import (
    ARIMAModel,
    ExponentialSmoothingModel,
    HoltModel,
    HoltWintersModel,
)


def test_last_value_model():
    y_train = np.array([1.0, 2.0, 3.0])
    model = LastValueModel()
    model.fit(y_train)
    preds = model.predict(2)
    assert np.array_equal(preds, [3.0, 3.0])


def test_seasonal_naive_model():
    y_train = np.array([1.0, 2.0, 3.0, 4.0])
    model = SeasonalNaiveModel(seasonality=2)
    model.fit(y_train)
    preds = model.predict(3)
    assert np.array_equal(preds, [3.0, 4.0, 3.0])


def test_moving_average_model():
    y_train = np.array([1.0, 2.0, 3.0])
    model = MovingAverageModel(window=2)
    model.fit(y_train)
    preds = model.predict(2)
    assert np.array_equal(preds, [2.5, 2.5])


def test_statistical_models():
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

    models = [
        ExponentialSmoothingModel(),
        HoltModel(),
        HoltWintersModel(seasonal_periods=2),
        ARIMAModel(order=(1, 0, 0)),
    ]

    for model in models:
        model.fit(y_train)
        preds = model.predict(2)
        assert len(preds) == 2
