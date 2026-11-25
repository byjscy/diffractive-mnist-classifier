"""Export the official MNIST splits as image folders and label lists."""
import argparse
import gzip
import struct
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def export_split(source, destination, prefix, expected_count):
    image_path = source / f"{prefix}-images-idx3-ubyte.gz"
    label_path = source / f"{prefix}-labels-idx1-ubyte.gz"
    with gzip.open(image_path, "rb") as images, gzip.open(label_path, "rb") as labels:
        image_magic, count, rows, cols = struct.unpack(">4I", images.read(16))
        label_magic, label_count = struct.unpack(">2I", labels.read(8))
        if (image_magic, label_magic, count, label_count, rows, cols) != (
            2051, 2049, expected_count, expected_count, 28, 28
        ):
            raise ValueError(f"Unexpected MNIST header in {image_path} or {label_path}")
        pixels = images.read()
        targets = labels.read()
    if len(pixels) != count * rows * cols or len(targets) != count or max(targets) > 9:
        raise ValueError(f"Invalid MNIST payload for {prefix}")

    folder = destination / "images"
    folder.mkdir(parents=True, exist_ok=True)
    image_size = rows * cols
    with (destination / "labels.txt").open("w", encoding="utf-8") as records:
        for i, label in enumerate(targets):
            name = f"{i:05d}.png"
            start = i * image_size
            Image.frombytes("L", (cols, rows), pixels[start:start + image_size]).save(folder / name)
            records.write(f"{name} {label}\n")
    print(f"{destination.name}: {count} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT, help="Directory containing four MNIST .gz files")
    args = parser.parse_args()
    export_split(args.source, ROOT / "data/mnist/train", "train", 60000)
    export_split(args.source, ROOT / "data/mnist/test", "t10k", 10000)


if __name__ == "__main__":
    main()
