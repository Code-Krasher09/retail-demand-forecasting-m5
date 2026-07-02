import numpy as np

from src.evaluation.metrics import mae, mape, rmse, rmsse


def test_rmse():
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    assert np.isclose(rmse(y_true, y_pred), 0.612372435)


def test_mae():
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    assert np.isclose(mae(y_true, y_pred), 0.5)


def test_mape():
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([9.0, 22.0])
    assert np.isclose(mape(y_true, y_pred), 0.1)


def test_rmsse():
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.5, 2.5])
    y_train = np.array([0.0, 1.0, 2.0])
    assert np.isclose(rmsse(y_true, y_pred, y_train), 0.5)
