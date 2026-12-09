"""Download MNIST and save it as .npy files for experiments/mnist/train.mojo.

Fetches the four original IDX files (~11 MB total) from the mirror that
torchvision uses, checks their MD5 sums, and writes uint8 arrays to
data/mnist/ in the repository root.
"""

import gzip
import hashlib
import pathlib
import urllib.request

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": (
        "train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "train_labels": (
        "train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "test_images": (
        "t10k-images-idx3-ubyte.gz",
        "9fb629c4189551a2d022fa330f9573f3",
    ),
    "test_labels": (
        "t10k-labels-idx1-ubyte.gz",
        "ec29112dd5afa0611ce80d1b7f02629c",
    ),
}
OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "mnist"


def parse_idx(raw: bytes) -> np.ndarray:
    """Decode an IDX file: big-endian header, then uint8 data."""
    ndim = raw[3]
    shape = tuple(
        int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)
    )
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (filename, md5) in FILES.items():
        target = OUT_DIR / f"{name}.npy"
        if target.exists():
            print(f"{target} exists, skipping")
            continue
        print(f"Downloading {filename}")
        with urllib.request.urlopen(MIRROR + filename, timeout=60) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest() != md5:
            raise SystemExit(f"MD5 mismatch for {filename}; not saving it")
        array = parse_idx(gzip.decompress(data))
        np.save(target, array)
        print(f"  saved {target} {array.shape}")


if __name__ == "__main__":
    main()
