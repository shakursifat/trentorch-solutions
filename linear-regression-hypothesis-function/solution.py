import numpy as np


def linear(input: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """
    input:  shape (batch_size, in_features)
    weight: shape (out_features, in_features)
    bias:   shape (out_features,), or None

    Returns:
        output with shape (batch_size, out_features)
    """
    input = np.asarray(input)
    weight = np.asarray(weight)
    if bias is None:
        bias = np.array([0])
    output = np.float32(input@weight.T + bias)
    return output
