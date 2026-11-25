
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "data/historical/labels").mkdir(parents=True, exist_ok=True)

import gzip
import numpy as np

# MNIST标签二进制文件路径
mnist_label_path = str(ROOT / "t10k-labels-idx1-ubyte.gz")
# 生成的标签文件路径
output_label_file = str(ROOT / "data/historical/labels/numbered_test_labels.txt")

# 解析MNIST标签二进制文件
def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_labels = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

# 提取标签
labels = load_mnist_labels(mnist_label_path)

# 生成标签文件（假设图像名按0000.png、0001.png...命名）
with open(output_label_file, "w", encoding="utf-8") as f:
    for idx, label in enumerate(labels):
        img_name = f"{idx:04d}.png"  # 生成4位数字的图像名
        f.write(f"{img_name} {label}\n")

print(f"MNIST标签文件已生成：{output_label_file}")
