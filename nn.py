from num_grad import Tensor
from functional import im2col, max_pool2d

class Linear:

    def __init__(self, in_features : int, out_features : int):
        self.weight = Tensor.randn(shape=(in_features, out_features), std=(2 / in_features) ** 0.5)
        self.bias = Tensor.zeros(shape=(out_features, ))

    def __call__(self, x : Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class MLP: 

    def __init__(self, layer_sizes : list[int]):
        self.layer_sizes = layer_sizes
        self.layers = [Linear(layer_sizes[i], layer_sizes[i + 1]) for i in range(len(layer_sizes) - 1)]

    def __call__(self, x : Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        x = self.layers[-1](x)
        return x

    def parameters(self) -> list[Tensor]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


class LayerNorm:

    def __init__(self, n_embd : int, eps : float = 1e-5):
        self.n_embd = n_embd
        self.eps = eps
        self.weight = Tensor.ones(shape=(self.n_embd, ), std=0.02)
        self.bias = Tensor.zeros(shape=(n_embd, ))

    def __call__(self, x : Tensor):
        mean = x.sum(axis=-1, keepdims=True) / self.n_embd
        var = (((x - mean)**2).sum(axis=-1, keepdims=True) / self.n_embd)
        std = (var + self.eps)**0.5
        x = (x - std) / mean
        return x * self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]
