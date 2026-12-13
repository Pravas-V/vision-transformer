# vision transformer from scratch

a transformer image classifier built from scratch on Fashion-MNIST, using only numpy and python.

## project outline

1. no deep learning frameworks were imported, everything is written using numpy and python
2. custom autograd engine with forward and backward passes (mirrors the style of [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy)
3. linear layers, mlps, layernorms, attention, transformer blocks and the classifier are laid out as their own classes
4. each image is split into tokens (its 28 rows), embedded, given a learned position embedding, passed through transformer blocks, averaged and classified into 10 classes
5. train and test loss are tracked side by side during training to catch overfitting

## files

- `num_grad.py` - the Tensor class and autograd engine (add, mul, pow, matmul, transpose, reshape, sum, max, exp, log, relu)
- `nn.py` - Linear, MLP, LayerNorm, Head (self attention), Block, TransformerClassifier
- `functional.py` - softmax, cross entropy
- `optim.py` - AdamW
- `datasets.py` - reads the raw idx files and returns numpy arrays
- `transformer.py` - training and evaluation

## architecture

```
image (784,) -> 28 rows of 28 pixels (28, 28)
-> linear 28 -> 64, + position embedding     (28, 64)
-> block x n:
     x = x + attention(layernorm(x))
     x = x + mlp(layernorm(x))               (28, 64)
-> layernorm, average over rows              (64,)
-> linear 64 -> 10                           (10,) logits
```

## setup

1. download the 4 raw files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) from [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
2. put them in a `data/` folder in the project root
3. `pip install numpy`
4. `python transformer.py`

## credits

- dataset: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (Xiao, Rasul and Vollgraf, 2017), MIT license
- autograd style: [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy
- transformer: "Attention Is All You Need" (Vaswani et al., 2017), vision transformer: "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2020)