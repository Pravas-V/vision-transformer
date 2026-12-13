import numpy as np
from num_grad import Tensor
from optim import AdamW
from nn import TransformerClassifier
from functional import softmax, cross_entropy
from datasets import load_fashion_mnist, get_batch


def evaluate(model: TransformerClassifier, images: np.ndarray, labels: np.ndarray, image_size: int, chunk_size: int = 1000) -> float:
    correct = 0
    for start in range(0, len(images), chunk_size):
        xb = images[start : start + chunk_size]
        yb = labels[start : start + chunk_size]
        xb = xb.reshape(len(yb), model.seq_len, model.)
        logits = model(Tensor(xb))
        correct += np.sum(np.argmax(logits.data, axis=1) == yb)
    return correct / len(images)    


def train(model: TransformerClassifier, train_images: np.ndarray, train_labels: np.ndarray,
          test_images: np.ndarray, test_labels: np.ndarray, seq_len: int = 28, token_dim: int = 28,
          n_embd : int = 64, n_blocks : int = 2, n_classes : int = 10,
          steps: int = 3000, lr: float = 1e-3, batch_size: int = 128) -> list[float]:

    opt = AdamW(model.parameters(), lr=lr)    

    losses = []
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.lr = opt.lr / 10

        xb, yb = get_batch(train_images, train_labels, batch_size=batch_size)
        xb = xb.reshape(batch_size, seq_len, token_dim)
        logits = model(Tensor(xb))
        probs = softmax(logits, dim=-1)
        loss = cross_entropy(probs, yb)
        losses.append(loss.data)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 0 or (step + 1) % 1000 == 0:
            test_acc = evaluate(model, test_images, test_labels)
            print(f'step {step + 1}: train loss = {loss.data:.4f}, test acc = {test_acc:.4f}')

    return losses


if __name__ == "__main__":
    train_labels, train_images, test_labels, test_images = load_fashion_mnist()
    model = TransformerClassifier(seq_len=28, token_dim=28, n_embd=64, n_blocks=2, n_classes=10)  
    losses = train(model, train_images, train_labels, test_images, test_labels)  