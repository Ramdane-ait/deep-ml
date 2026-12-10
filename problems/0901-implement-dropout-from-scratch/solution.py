import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if p == 0.0: 
        return x
    if training == True:
        x = torch.where(torch.rand(x.shape[0]) > p, x / (1 - p), 0)
    return x
