import numpy as np


def mse_loss(input: np.ndarray, target: np.ndarray, reduction: str = "mean") -> float | np.ndarray:
    """
    input:     shape matching target, any shape
    target:    shape matching input, any shape
    reduction: 'mean' | 'sum' | 'none'

    Returns:
        a Python float when reduction is 'mean' or 'sum';
        an array shaped like input when reduction is 'none'
    """
    mse_loss_array = (input-target)*(input-target)

    if reduction == "mean" :
        return np.mean(mse_loss_array)
    elif reduction == "sum":
        return np.sum(mse_loss_array)
    elif reduction == "none":
        return mse_loss_array
    else:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
