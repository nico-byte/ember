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
EVAL_BATCH = 512


def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The images as [N, 16384] bytes, without a copy, and the labels.

    The images stay bytes (1 GB for the training set, 4 GB as float32).
    `batch` converts and normalizes each batch.
    """
    images = np.load(DATA_DIR / f"{split}_images.npy")
    y = np.load(DATA_DIR / f"{split}_labels.npy").astype(np.int64)
    return torch.from_numpy(images.reshape(len(images), INPUTS)), torch.from_numpy(y)


def batch(
    images: torch.Tensor, idx: torch.Tensor | slice, scale: float, shift: float
) -> torch.Tensor:
    """Gather rows of byte images and normalize them as float32."""
    return images[idx].float().mul_(scale).add_(shift)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("epochs", type=int, nargs="?", default=5)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # Normalize bytes b to (b / 255 - mean) / std while gathering batches.
    mean, std = np.load(DATA_DIR / "stats.npy")
    scale, shift = 1.0 / (255.0 * std), -mean / std
    train_x, train_y = load("train")
    test_x, test_y = load("test")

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
            x = batch(train_x, idx, scale, shift)
            loss = F.cross_entropy(fc2(F.relu(fc1(x))), train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        seconds = time.perf_counter() - start
        correct = 0
        with torch.no_grad():
            for i in range(0, len(test_y), EVAL_BATCH):
                rows = slice(i, i + EVAL_BATCH)
                x = batch(test_x, rows, scale, shift)
                pred = fc2(F.relu(fc1(x))).argmax(dim=1)
                correct += (pred == test_y[rows]).sum().item()
        accuracy = correct / len(test_y)
        print(
            f"epoch {epoch} | loss {total_loss / steps:.4f} | test accuracy "
            f"{100 * accuracy:.2f} % | {seconds:.2f} s"
        )


if __name__ == "__main__":
    main()
