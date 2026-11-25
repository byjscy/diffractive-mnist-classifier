
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "data/historical/labels").mkdir(parents=True, exist_ok=True)

import gzip
import numpy as np
import os

# 配置路径
MNIST_LABEL_PATH = str(ROOT / "t10k-labels-idx1-ubyte.gz")  # MNIST二进制标签
IMG_DIR = str(ROOT / "data/historical/mnist_test_images")
NEW_LABEL_FILE = str(ROOT / "data/historical/labels/matched_image_labels.txt")
IMAGE_EXTENSIONS = ('.jpg', '.png')

# 解析MNIST标签
def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_labels = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

mnist_labels = load_mnist_labels(MNIST_LABEL_PATH)

# 获取图像名并按编号排序
img_names = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(IMAGE_EXTENSIONS)]
# 按图像名中的数字编号排序（确保与MNIST标签顺序一致）
img_names.sort(key=lambda x: int(''.join([c for c in x if c.isdigit()])))

# 生成标签文件
with open(NEW_LABEL_FILE, 'w', encoding='utf-8') as f:
    for idx, img_name in enumerate(img_names):
        if idx < len(mnist_labels):
            f.write(f"{img_name} {mnist_labels[idx]}\n")
        else:
            print(f"警告：图像{img_name}超出MNIST标签数量，跳过")

print(f"最终标签文件已生成：{NEW_LABEL_FILE}")
print(f"匹配 {min(len(img_names), len(mnist_labels))} 条图像-标签")
