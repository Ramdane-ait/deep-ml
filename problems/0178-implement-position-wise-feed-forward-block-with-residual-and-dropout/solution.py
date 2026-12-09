import numpy as np

def ffn(x: list[float], W1: list[list[float]], b1: list[float], W2: list[list[float]], b2: list[float], dropout_p: float=0.1, seed: int=42) -> list[float]:
    """
    Implement a position-wise feed-forward block with residual and dropout.

    Args:
        x: input vector
        W1, b1: first linear layer parameters
        W2, b2: second linear layer parameters
        dropout_p: dropout probability
        seed: random seed for reproducibility

    Returns:
        Output vector after FFN block (rounded to 4 decimals)
    """
    # Your code here
    h = np.maximum(0, np.dot(W1, x) + b1)
    y = np.dot(W2, h) + b2
    np.random.seed(seed)
    dropout = np.random.rand(y.shape[0])
    y = np.where(dropout > dropout_p, y * 1 / (1 - dropout_p), 0)
    return x + y