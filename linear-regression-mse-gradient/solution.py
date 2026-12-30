import numpy as np


def mse_gradient(
    input: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    input:  shape (batch_size, in_features)
    weight: shape (out_features, in_features)
    bias:   shape (out_features,), or None
    target: shape (batch_size, out_features)

    Returns:
        grad_weight: same shape as weight
        grad_bias: same shape as bias, or None if bias is None
    """
    output = np.asarray(input @ weight.T + (bias if bias is not None else 0))

    mse_loss = output - target

    mse_gradient_w = (2.0 / output.size) * (mse_loss.T @ input)
    mse_gradient_b = (2.0 / output.size) * np.sum(mse_loss, axis=0) if bias is not None else None

    return mse_gradient_w, mse_gradient_b
