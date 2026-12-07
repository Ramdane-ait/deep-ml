import numpy as np

def causal_cumulative_mean(X: np.ndarray) -> np.ndarray:
    """
    Args:
        X: numpy array of shape (B, T, C)
    Returns:
        numpy array of shape (B, T, C) where output[b, t] is the mean of X[b, :t+1]
        along the time dimension, computed via a lower-triangular weight matrix and
        a batched matrix multiplication.
    """
    W = np.tril(np.ones((X.shape[1], X.shape[1])))
    W = W / W.sum(axis=1,keepdims=True)
    return W @ X