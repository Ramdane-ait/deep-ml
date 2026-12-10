import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    xmean = torch.mean(x, dim=-1, keepdim=True)
    xvar = torch.var(x, dim=-1, keepdim=True, correction=0)
    norm = (x - xmean) / torch.sqrt(xvar + eps)
    return gamma * norm + beta
