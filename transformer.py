import numpy as np
from num_grad import Tensor
from optim import AdamW
from nn import TransformerClassifier
from functional import softmax, cross_entropy
from datasets import load_fashion_mnist, get_batch


def to_tokens(model: TransformerClassifier, images: np.ndarray) -> Tensor:
    '''(N, 784) -> (N, seq_len, token_dim) Tensor'''
    return Tensor(images.reshape(len(images), model.seq_len, model.token_dim))


def estimate(model: TransformerClassifier, images: np.ndarray, labels: np.ndarray,
             chunk_size: int = 1000) -> tuple[float, float]:
    '''average loss and accuracy over all given images (no training)'''
    total_loss, correct = 0.0, 0
    for i in range(0, len(images), chunk_size):
        xb, yb = images[i:i + chunk_size], labels[i:i + chunk_size]
        logits = model(to_tokens(model, xb))
        total_loss += cross_entropy(softmax(logits, dim=-1), yb).data * len(yb)
        correct += np.sum(logits.data.argmax(axis=1) == yb)
    return total_loss / len(images), correct / len(images)


def train(model: TransformerClassifier,
          train_images: np.ndarray, train_labels: np.ndarray,
          test_images: np.ndarray, test_labels: np.ndarray,
          steps: int = 3000, lr: float = 1e-3, batch_size: int = 128,
          eval_every: int = 250, eval_size: int = 2000) -> None:
    opt = AdamW(model.parameters(), lr=lr)

    for step in range(1, steps + 1):
        if step == int(0.8 * steps):
            opt.lr /= 10

        xb, yb = get_batch(train_images, train_labels, batch_size)
        logits = model(to_tokens(model, xb))
        loss = cross_entropy(softmax(logits, dim=-1), yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 1 or step % eval_every == 0:
            tr_loss, tr_acc = estimate(model, train_images[:eval_size], train_labels[:eval_size])
            te_loss, te_acc = estimate(model, test_images[:eval_size], test_labels[:eval_size])
            print(f'step {step}: train loss {tr_loss:.4f} acc {tr_acc:.4f} | '
                  f'test loss {te_loss:.4f} acc {te_acc:.4f}')

    _, test_acc = estimate(model, test_images, test_labels)
    print(f'final test acc (all 10k): {test_acc:.4f}')


if __name__ == '__main__':
    train_labels, train_images, test_labels, test_images = load_fashion_mnist()
    model = TransformerClassifier(seq_len=28, token_dim=28, n_embd=64, n_blocks=2, n_classes=10)
    train(model, train_images, train_labels, test_images, test_labels)