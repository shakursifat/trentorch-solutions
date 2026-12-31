import numpy as np


def gd_step(
    weight: np.ndarray,
    bias: np.ndarray | None,
    grad_weight: np.ndarray,
    grad_bias: np.ndarray | None,
    lr: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Apply one gradient-descent update.

    Returns:
        updated_weight, updated_bias
    """
    new_weight = weight - lr*grad_weight
    if bias is None:
        new_bias = -lr*grad_bias if grad_bias is not None else None
    else:
        if grad_bias is None:
            new_bias = bias
        else:
            new_bias = bias - lr*grad_bias

    return new_weight, new_bias
