import numpy as np

def read_idx(path : str, offset : int) -> np.ndarray:
    f = open(path, "rb")
    buf = f.read()
    f.close()
    out = np.frombuffer(buf, dtype=np.uint8, offset=offset)
    return out

def load_fashion_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_labels = read_idx("data/train-labels-idx1-ubyte", offset=8)
    train_images = read_idx("data/train-images-idx3-ubyte", offset=16).reshape(-1, 784) / 255
    test_labels = read_idx("data/t10k-labels-idx1-ubyte", offset=8)
    test_images = read_idx("data/t10k-images-idx3-ubyte", offset=16).reshape(-1, 784) / 255

    return train_labels, train_images, test_labels, test_images

def get_batch(images : np.ndarray, labels : np.ndarray, batch_size : int) -> tuple[np.ndarray, np.ndarray]:
    ixs = np.random.randint(0, len(images), size=batch_size)
    return images[ixs], labels[ixs]
