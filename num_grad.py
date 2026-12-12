import numpy as np

def _unbroadcast(grad : np.ndarray, shape : tuple[int]):
    '''Sums grad over every axis that broadcasting stretched until it matches shape'''
    # drop extra leading axes
    while grad.ndim > len(shape):          # grad has more dims than shape
        grad = grad.sum(axis=0)      # sum axis 0

    # collapse axes that were size 1
    for i, size in enumerate(shape):
        if size == 1:         # size is 1, grad.shape[i] isn't
            grad = grad.sum(axis = i, keepdims=True)  # sum axis i, keepdims=True

    return grad

class Tensor:

    def __init__(
            self,
            data,
            _children = ()
    ):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda : None
        self._prev = set(_children)


    def __add__(self, other): 

        if not isinstance(other, Tensor):
            other = Tensor(other) 

        out_data = self.data + other.data
        out = Tensor(out_data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        out_data = self.data * other.data
        out = Tensor(out_data, (self, other))

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _backward

        return out

    def __rmul__(self, other):
        return self * other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other) 

        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * self ** -1

    def __pow__(self, p : float):
        out_data = np.power(self.data, p)
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += p * np.power(self.data, p - 1) * out.grad
        out._backward = _backward

        return out

    def __neg__(self):
        out_data = -self.data
        out = Tensor(out_data, (self,))

        def _backward():
            self.grad += -out.grad
        out._backward = _backward

        return out

    def __matmul__(self, other : Tensor):
        out_data = self.data @ other.data
        out = Tensor(out_data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad @ other.data.swapaxes(-1, -2), self.shape)
            other.grad += _unbroadcast(self.data.swapaxes(-1, -2) @ out.grad, other.shape)
        out._backward = _backward

        return out

    def relu(self):
        mask = self.data > 0
        out_data = self.data * mask
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += out.grad * mask
        out._backward = _backward

        return out

    def exp(self):
        out_data = np.exp(self.data)
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward

        return out

    def log(self):
        out_data = np.log(self.data)
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward

        return out

    def sum(self, axis : int | None = None, keepdims : bool = False):
        out_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        out = Tensor(out_data, (self, ))

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += grad
        out._backward = _backward

        return out

    def max(self, axis : tuple):
        out_data = np.max(self.data, axis=axis)
        out = Tensor(out_data, (self, ))

        def _backward():
            mask = np.max(self.data, axis=axis, keepdims=True) == self.data
            self.grad += mask * np.expand_dims(out.grad, axis)
        out._backward = _backward

        return out

    def reshape(self, *shape : int):
        out_data = self.data.reshape(shape)
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += out.grad.reshape(self.shape)
        out._backward = _backward

        return out

    def transpose(self, dim0, dim1):
        out_data = self.data.swapaxes(dim0, dim1)
        out = Tensor(out_data, (self, ))

        def _backward():
            self.grad += out.grad.swapaxes(dim0, dim1)

        out._backward = _backward

        return out

    def backward(self):
        self.grad = np.ones_like(self.data)
        stack = [self]
        state = {}
        topo = []
        while stack:
            cur = stack.pop()
            if cur not in state:
                stack.append(cur)
                state[cur] = 1
                for node in cur._prev:
                    stack.append(node)
            elif state[cur] == 1:
                topo.append(cur)
                state[cur] = 2

        for node in reversed(topo):
            node._backward()

    @property
    def shape(self):
        return self.data.shape

    @classmethod
    def randn(cls, shape, std=1.0):
        out_data = np.random.normal(size=shape, scale=std)
        return cls(out_data)

    @classmethod
    def zeros(cls, shape):
        out_data = np.zeros(shape)
        return cls(out_data)

    @classmethod
    def ones(cls, shape):
        out_data = np.ones(shape)
        return cls(out_data)
    

    



