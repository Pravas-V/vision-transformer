import numpy as np
from num_grad import Tensor

def softmax(x : Tensor, dim : int) -> Tensor:
    x = x - x.data.max(axis=dim, keepdims=True)
    e = x.exp()
    return e / e.sum(axis=dim, keepdims=True)

def cross_entropy(probs : Tensor, targets : np.ndarray) -> Tensor:
    B, D = probs.shape
    one_hot = np.zeros(shape=(B, D))
    for i in range(B):
        one_hot[i, targets[i]] = 1.0
    p = probs.log() * one_hot
    tot_loss = p.sum()
    return -tot_loss / B

def mse_loss(pred : Tensor, targets : np.ndarray) -> Tensor:
    e_sq = (pred - targets)**2
    return e_sq.sum() / len(targets)