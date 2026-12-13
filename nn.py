from num_grad import Tensor
from functional import softmax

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
        self.weight = Tensor.ones(shape=(self.n_embd, ))
        self.bias = Tensor.zeros(shape=(n_embd, ))

    def __call__(self, x : Tensor):
        mean = x.sum(axis=-1, keepdims=True) / self.n_embd
        var = (((x - mean)**2).sum(axis=-1, keepdims=True) / self.n_embd)
        std = (var + self.eps)**0.5
        x = (x - mean) / std
        return x * self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class Head:

    def __init__(self, n_embd : int, head_size : int):
        self.head_size = head_size
        self.query = Linear(n_embd, head_size)
        self.key = Linear(n_embd, head_size)
        self.value = Linear(n_embd, head_size)

    def __call__(self, x : Tensor):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = q @ k.transpose(-2, -1) 
        scores = scores * self.head_size**(-0.5)
        att = softmax(scores, dim=-1)
        return att @ v

    def parameters(self) -> list[Tensor]:
        return self.query.parameters() + self.key.parameters() + self.value.parameters()
    

class Block:

    def __init__(self, n_embd : int):
        self.n_embd = n_embd
        self.ln1 = LayerNorm(n_embd)
        self.attn = Head(n_embd, n_embd)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP([n_embd, 4 * n_embd, n_embd])

    def __call__(self, x : Tensor):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def parameters(self) -> list[Tensor]:
        return self.ln1.parameters() + self.attn.parameters() + self.ln2.parameters() + self.mlp.parameters()
    

class TransformerClassifier:

    def __init__(self, seq_len, token_dim, n_embd, n_blocks, n_classes):
        self.embed = Linear(token_dim, n_embd)
        self.pos = Tensor.randn((seq_len, n_embd), std=0.02)
        self.blocks = [Block(n_embd) for _ in range(n_blocks)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, n_classes)
        self.seq_len = seq_len
        self.token_dim = token_dim

    def __call__(self, x : Tensor):
        '''
        x : (B, seq_len, token_dim)
        '''
        x = self.embed(x) + self.pos
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        x = x.sum(axis=1) / self.seq_len

        x = self.head(x)
        return x

    def parameters(self):
        params = self.embed.parameters() + [self.pos] + self.ln_f.parameters() + self.head.parameters()
        for b in self.blocks:
            params.extend(b.parameters())
        return params




        