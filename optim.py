import numpy as np
from num_grad import Tensor

class AdamW:

    def __init__(self, params : list[Tensor], lr : float = 1e-3, beta_1 : float = 0.9, beta_2 : float = 0.999, eps : float = 1e-8, weight_decay : float = 0.01):
        self.params = params
        self.lr = lr
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.eps = eps
        self.weight_decay = weight_decay
        self.d_m = {}
        self.d_v = {}
        self.t = 1

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self) -> None:
        for ix, param in enumerate(self.params):
            m = self.beta_1 * self.d_m.get(ix, np.zeros_like(param.data)) + (1 - self.beta_1) * param.grad
            self.d_m[ix] = m
            v = self.beta_2 * self.d_v.get(ix, np.zeros_like(param.data)) + (1 - self.beta_2) * param.grad ** 2
            self.d_v[ix] = v
            m_c = m / (1 - self.beta_1**self.t)
            v_c = v / (1 - self.beta_2**self.t)
            param.data -= self.lr * (m_c / (v_c**0.5 + self.eps))
            param.data -= self.lr * self.weight_decay * param.data

        self.t += 1



    