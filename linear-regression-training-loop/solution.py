import numpy as np


def train_linear_regression(
    input: np.ndarray,
    target: np.ndarray,
    lr: float,
    epochs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    input:  shape (batch_size, in_features)
    target: shape (batch_size,), one target value per sample
    lr: learning rate
    epochs: number of full-batch gradient-descent steps

    Returns:
        weight: shape (1, in_features)
        bias: shape (1,)
    """
    input = np.asarray(input)
    target = np.asarray(target).reshape(-1, 1)
    weight = np.zeros((1, input.shape[1]))
    bias = np.zeros(1)

    for i in range(epochs):
        mse_gradient_w, mse_gradient_b = mse_gradient(input, weight, bias, target)
        weight, bias = gd_step(weight, bias, mse_gradient_w, mse_gradient_b, lr)

    return weight, bias
