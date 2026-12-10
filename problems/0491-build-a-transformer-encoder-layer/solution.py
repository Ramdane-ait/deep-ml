import numpy as np

def softmax(X: np.ndarray) -> np.ndarray:
    ex = np.exp(X - np.max(X, axis=-1, keepdims=True))
    return ex / np.sum(ex, axis=-1, keepdims=True)

def attn(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    d_k = Q.shape[-1]
    att = (Q @ K.swapaxes(-1, -2)) / np.sqrt(d_k)
    return softmax(att) @ V


def mh_attn(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,W_o: np.ndarray, num_heads: int):
    batch_size, seq_len, d_model = X.shape
    assert d_model % num_heads == 0
    d_k = d_model // num_heads
    Q = (X @ W_q).reshape((batch_size, seq_len, num_heads, d_k)).transpose((0,2,1,3))
    K = (X @ W_k).reshape((batch_size, seq_len, num_heads, d_k)).transpose((0,2,1,3))
    V = (X @ W_v).reshape((batch_size, seq_len, num_heads, d_k)).transpose((0,2,1,3))
    heads = attn(Q, K, V)
    
    heads = heads.transpose((0,2,1,3))
    heads = heads.reshape((batch_size, seq_len, d_model))

    return  heads @ W_o


def layerNorm(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float):
    xmean = np.mean(X, axis=-1, keepdims=True)
    xvar = np.var(X, axis=-1, keepdims=True)
    return gamma * ((X - xmean) / np.sqrt(xvar + eps)) + beta


def ffn(X, W1: np.ndarray, b1: np.ndarray,W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    return np.maximum(0, X @ W1 + b1) @ W2 + b2
    

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    h1 = layerNorm(X + mh_attn(X, weights['W_q'], weights['W_k'], weights['W_v'],weights['W_o'], num_heads), weights['gamma1'], weights['beta1'], eps)
    h2 = layerNorm(h1 + ffn(h1, weights['W1'], weights['b1'], weights['W2'], weights['b2']),  weights['gamma2'], weights['beta2'], eps)
    return h2
