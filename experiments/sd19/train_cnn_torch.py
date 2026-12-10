"""PyTorch reference for experiments/sd19/train_cnn.mojo: same model, data and SGD.

    uv run python experiments/sd19/train_cnn_torch.py [epochs] [--profile]

With --profile, prints the memory that autograd saves for the backward pass
in one step, counting each storage once.
"""

import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sd19"
SIDE = 128
BATCH = 128
LR = 0.02
SEED = 42
EVAL_BATCH = 250


def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The images as [N, 1, 128, 128] bytes, without a copy, and the labels."""
    images = np.load(DATA_DIR / f"{split}_images.npy")
    y = np.load(DATA_DIR / f"{split}_labels.npy").astype(np.int64)
    return torch.from_numpy(
        images.reshape(len(images), 1, SIDE, SIDE)
    ), torch.from_numpy(y)


def batch(
    images: torch.Tensor, idx: torch.Tensor | slice, scale: float, shift: float
) -> torch.Tensor:
    """Gather byte images and normalize them as float32."""
    return images[idx].float().mul_(scale).add_(shift)


class CNN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = torch.nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = torch.nn.Linear(64 * 16 * 16, 128)
        self.fc2 = torch.nn.Linear(128, 10)
        # Same initialization as Ember: He uniform for the convolutions,
        # Xavier uniform for the linear layers, zero biases.
        for conv in (self.conv1, self.conv2, self.conv3):
            torch.nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu")
        for fc in (self.fc1, self.fc2):
            torch.nn.init.xavier_uniform_(fc.weight)
        for layer in (self.conv1, self.conv2, self.conv3, self.fc1, self.fc2):
            torch.nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def profile_step(model: CNN, x: torch.Tensor, y: torch.Tensor) -> None:
    """Print the bytes that autograd saves for the backward pass."""
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    storages: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        ptr = t.untyped_storage().data_ptr()
        if ptr not in params:
            storages[ptr] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = F.cross_entropy(model(x), y)
    saved = sum(storages.values())
    model.zero_grad()
    loss.backward()
    print(f"Memory of one step, batch {BATCH} (MB):")
    print(f"  saved for the backward pass       {saved / 1e6:.1f}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    epochs = int(args[0]) if args else 2
    profile = "--profile" in sys.argv
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # Normalize bytes b to (b / 255 - mean) / std while gathering batches.
    mean, std = np.load(DATA_DIR / "stats.npy")
    scale, shift = 1.0 / (255.0 * std), -mean / std
    train_x, train_y = load("train")
    test_x, test_y = load("test")

    model = CNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    n = len(train_y)
    steps = n // BATCH  # drop the last partial batch
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads")
    for epoch in range(1, epochs + 1):
        order = torch.from_numpy(np.random.permutation(n))
        start = time.perf_counter()
        total_loss = 0.0
        for step in range(steps):
            idx = order[step * BATCH : (step + 1) * BATCH]
            x = batch(train_x, idx, scale, shift)
            if profile and epoch == 1 and step == 20:
                profile_step(model, x, train_y[idx])
            loss = F.cross_entropy(model(x), train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        seconds = time.perf_counter() - start
        correct = 0
        with torch.no_grad():
            for i in range(0, len(test_y), EVAL_BATCH):
                rows = slice(i, i + EVAL_BATCH)
                pred = model(batch(test_x, rows, scale, shift)).argmax(dim=1)
                correct += (pred == test_y[rows]).sum().item()
        print(
            f"epoch {epoch} | loss {total_loss / steps:.4f} | test accuracy "
            f"{100 * correct / len(test_y):.2f} % | {seconds:.2f} s"
        )


if __name__ == "__main__":
    main()
