"""Download NIST Special Database 19 and save a digits sample as .npy files.

SD19 holds handwritten characters as 128x128 black-and-white PNGs, the source
that MNIST and EMNIST were derived from. This script downloads by_class.zip
(~1 GB, MD5-checked) into data/sd19/, reads the digit classes straight from
the zip, and writes uint8 arrays to data/sd19/ in the repository root:

    train_images.npy  [N, 128, 128]   digits are bright on black, like MNIST
    train_labels.npy  [N]
    test_images.npy / test_labels.npy

The test set comes from partition hsf_4 and the training set from the other
partitions, NIST's own split, so no writer appears in both. A seeded random
sample keeps the arrays MNIST-sized by default (60,000 / 10,000); all digits
at 128x128 would need ~26 GB as float32.

    uv run python experiments/sd19/download.py [--train N] [--test N]
"""

import argparse
import hashlib
import io
import pathlib
import re
import urllib.request
import zipfile

import numpy as np
from PIL import Image

URL = "https://s3.amazonaws.com/nist-srd/SD19/by_class.zip"
MD5 = "79572b1694a8506f2b722c7be54130c4"
OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sd19"
ZIP_PATH = OUT_DIR / "by_class.zip"
SIDE = 128
SEED = 42
# by_class/<class as hex ASCII>/hsf_<partition>/<file>.png; digits are 30-39.
PATTERN = re.compile(r"by_class/3([0-9])/hsf_(\d)/[^/]+\.png$")


def download() -> None:
    if ZIP_PATH.exists():
        print(f"{ZIP_PATH} exists, skipping download")
        return
    part = ZIP_PATH.with_suffix(".zip.part")
    print(f"Downloading {URL} (~1 GB)")
    md5 = hashlib.md5()
    with urllib.request.urlopen(URL, timeout=60) as response, open(part, "wb") as f:
        while chunk := response.read(1 << 20):
            md5.update(chunk)
            f.write(chunk)
    if md5.hexdigest() != MD5:
        part.unlink()
        raise SystemExit("MD5 mismatch for by_class.zip; deleted the download")
    part.rename(ZIP_PATH)


def convert(zf: zipfile.ZipFile, names: list[str]) -> np.ndarray:
    images = np.empty((len(names), SIDE, SIDE), dtype=np.uint8)
    for i, name in enumerate(names):
        with Image.open(io.BytesIO(zf.read(name))) as img:
            images[i] = 255 - np.asarray(img.convert("L"))
    return images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=60_000)
    parser.add_argument("--test", type=int, default=10_000)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download()
    rng = np.random.default_rng(SEED)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        pools = {"train": [], "test": []}
        for name in zf.namelist():
            match = PATTERN.search(name)
            if match:
                split = "test" if match[2] == "4" else "train"
                pools[split].append((name, int(match[1])))
        for split, count in (("train", args.train), ("test", args.test)):
            pool = sorted(pools[split])
            print(f"{split}: {len(pool)} digits available, sampling {count}")
            pick = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
            names = [pool[i][0] for i in pick]
            labels = np.array([pool[i][1] for i in pick], dtype=np.uint8)
            images = convert(zf, names)
            np.save(OUT_DIR / f"{split}_images.npy", images)
            np.save(OUT_DIR / f"{split}_labels.npy", labels)
            print(f"  saved {split} {images.shape}, labels {np.bincount(labels)}")
            if split == "train":
                save_stats(images)


def save_stats(images: np.ndarray) -> None:
    """Save the training pixels' mean and std (in [0, 1]) for normalization.

    Accumulated in chunks: a float64 copy of the whole set would be ~8 GB.
    """
    total = total_sq = 0.0
    for chunk in np.array_split(images, max(1, len(images) // 1000)):
        values = chunk.astype(np.float64) / 255.0
        total += values.sum()
        total_sq += np.square(values).sum()
    count = images.size
    mean = total / count
    std = (total_sq / count - mean * mean) ** 0.5
    np.save(OUT_DIR / "stats.npy", np.array([mean, std], dtype=np.float64))
    print(f"  saved stats: mean {mean:.4f}, std {std:.4f}")


if __name__ == "__main__":
    main()
