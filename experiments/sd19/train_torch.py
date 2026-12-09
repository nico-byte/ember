"""PyTorch reference for experiments/sd19/train.mojo: same model, data and SGD.

    uv run python experiments/sd19/train_torch.py [epochs] [--hidden N] [--batch N]
"""

import argparse
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sd19"
INPUTS = 128 * 128
LR = 0.01
SEED = 42


def load(split: str, mean: float, std: float) -> tuple[torch.Tensor, torch.Tensor]:
    images = np.load(DATA_DIR / f"{split}_images.npy")
    # Normalize in place: the training set is ~4 GB as float32.
    x = images.reshape(len(images), INPUTS).astype(np.float32)
    np.multiply(x, 1.0 / (255.0 * std), out=x)
    np.subtract(x, mean / std, out=x)
    y = np.load(DATA_DIR / f"{split}_labels.npy").astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("epochs", type=int, nargs="?", default=5)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    mean, std = np.load(DATA_DIR / "stats.npy")
    train_x, train_y = load("train", mean, std)
    test_x, test_y = load("test", mean, std)

    # Same initialization as ember.nn.Linear: Xavier uniform, zero bias.
    fc1 = torch.nn.Linear(INPUTS, args.hidden)
    fc2 = torch.nn.Linear(args.hidden, 10)
    for layer in (fc1, fc2):
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    params = [*fc1.parameters(), *fc2.parameters()]
    optimizer = torch.optim.SGD(params, lr=LR)

    n = len(train_y)
    steps = n // args.batch  # drop the last partial batch
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads")
    print(f"train {tuple(train_x.shape)}, hidden {args.hidden}, batch {args.batch}")
    for epoch in range(1, args.epochs + 1):
        order = torch.from_numpy(np.random.permutation(n))
        start = time.perf_counter()
        total_loss = 0.0
        for step in range(steps):
            idx = order[step * args.batch : (step + 1) * args.batch]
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
