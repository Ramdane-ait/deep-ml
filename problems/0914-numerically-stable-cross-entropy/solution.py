import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    logs_sum = torch.logsumexp(logits, dim=-1)
    z = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    l = -z + logs_sum
    return l.mean()
