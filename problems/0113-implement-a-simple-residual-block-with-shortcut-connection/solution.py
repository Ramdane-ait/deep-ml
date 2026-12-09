import numpy as np

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # Your code here
    return np.maximum(0, x + np.dot(w2,(np.maximum(0, np.dot(w1, x)))))