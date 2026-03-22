import os
import pickle
from math import pi
import numpy as np


def _target_function(x, scaling=1, coeffs=None, coeff0=0.0):
    if coeffs is None:
        coeffs = [0.15 + 0.15j]
    res = coeff0
    for idx, coeff in enumerate(coeffs):
        exponent = complex(0, scaling * (idx + 1) * x)
        conj_coeff = coeff.conjugate()
        res += coeff * np.exp(exponent) + conj_coeff * np.exp(-exponent)
    return float(res.real)


def get_domain(x_steps=50):
    x_min, x_max = 0.0, 2 * pi
    n_train = int(x_steps)
    n_test = int(x_steps)
    x_train = np.linspace(x_min, x_max, n_train, endpoint=False)
    x_test = np.linspace(x_min, x_max, n_test)
    return x_test, x_train


def test_function(coeffs=None, x_train=None, x_test=None, scaling=1):
    if coeffs is None:
        coeffs = [[0.0], [0.2, 0.2]]
    if x_train is None:
        x_train = []
    if x_test is None:
        x_test = []

    coeff0 = 0.0
    complex_coeffs = []
    for i, _ in enumerate(coeffs):
        if i == 0:
            coeff0 = coeffs[i][0]
        else:
            complex_coeffs.append(complex(coeffs[i][0], coeffs[i][1]))

    y_train = np.array(
        [_target_function(x_i, scaling, complex_coeffs, coeff0) for x_i in x_train]
    )
    y_test = np.array(
        [_target_function(x_i, scaling, complex_coeffs, coeff0) for x_i in x_test]
    )
    return y_train, y_test


def prepare_dataset(base_dir, func_config):
    """Load one Fourier target from the original project dataset format."""
    degree = func_config["degree"]
    load_coefficients = func_config["load_coefficients"]

    x_test, x_train = get_domain(x_steps=int(load_coefficients.split("_")[1]))

    dataset_path = os.path.join(base_dir, "functions", f"{load_coefficients}.pickle")
    with open(dataset_path, "rb") as f:
        data = pickle.load(f)

    coeffs_all = data["degree_" + str(degree)]
    coeffs = coeffs_all[0]

    y_train, y_test = test_function(
        coeffs=coeffs,
        x_train=x_train,
        x_test=x_test,
        scaling=1,
    )
    return x_train, y_train, x_test, y_test

