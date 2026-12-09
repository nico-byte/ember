"""PyTorch reference for experiments/mnist/train.mojo: same model, data and SGD.

    uv run python experiments/mnist/train_torch.py [epochs]
"""

import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "mnist"
HIDDEN = 128
BATCH = 64
LR = 0.1
SEED = 42


def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    images = np.load(DATA_DIR / f"{split}_images.npy")
    x = images.reshape(len(images), 784).astype(np.float32) / 255.0
    x = (x - 0.1307) / 0.3081
    y = np.load(DATA_DIR / f"{split}_labels.npy").astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def main() -> None:
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_x, train_y = load("train")
    test_x, test_y = load("test")

    # Same initialization as ember.nn.Linear: Xavier uniform, zero bias.
    fc1 = torch.nn.Linear(784, HIDDEN)
    fc2 = torch.nn.Linear(HIDDEN, 10)
    for layer in (fc1, fc2):
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    params = [*fc1.parameters(), *fc2.parameters()]
    optimizer = torch.optim.SGD(params, lr=LR)

    n = len(train_y)
    steps = n // BATCH  # drop the last partial batch
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads")
    for epoch in range(1, epochs + 1):
        order = torch.from_numpy(np.random.permutation(n))
        start = time.perf_counter()
        total_loss = 0.0
        for step in range(steps):
            idx = order[step * BATCH : (step + 1) * BATCH]
            loss = F.cross_entropy(fc2(F.relu(fc1(train_x[idx]))), train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        seconds = time.perf_counter() - start
        with torch.no_grad():
            pred = fc2(F.relu(fc1(test_x))).argmax(dim=1)
            accuracy = (pred == test_y).float().mean().item()
        print(
            f"epoch {epoch} | loss {total_loss / steps:.4f} | test accuracy "
            f"{100 * accuracy:.2f} % | {seconds:.2f} s"
        )


if __name__ == "__main__":
    main()
