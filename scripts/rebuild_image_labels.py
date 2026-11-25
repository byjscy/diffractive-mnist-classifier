
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "data/historical/labels").mkdir(parents=True, exist_ok=True)

import gzip
import numpy as np
import os
from PIL import Image

# -------------------------- 配置路径 --------------------------
MNIST_LABEL_PATH = str(ROOT / "t10k-labels-idx1-ubyte.gz")  # MNIST二进制标签文件
IMG_DIR = str(ROOT / "data/historical/mnist_test_images")  # 图像文件夹
NEW_LABEL_FILE = str(ROOT / "data/historical/labels/mnist_test_labels_fixed.txt")  # 修复后的标签文件

# -------------------------- 解析MNIST标签 --------------------------
def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_labels = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

mnist_labels = load_mnist_labels(MNIST_LABEL_PATH)

# -------------------------- 遍历图像并生成标签文件 --------------------------
# 获取图像文件夹中的所有图像名（按编号排序，与MNIST标签顺序一致）
img_names = [f for f in os.listdir(IMG_DIR) if f.lower().endswith('.png')]
# 按图像编号排序（确保与MNIST标签顺序匹配）
img_names.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))

# 生成新的标签文件（一一对应）
with open(NEW_LABEL_FILE, 'w', encoding='utf-8') as f:
    for idx, img_name in enumerate(img_names):
        if idx < len(mnist_labels):
            label = mnist_labels[idx]
            f.write(f"{img_name} {label}\n")
        else:
            print(f"警告：图像{img_name}超出MNIST标签数量，跳过")

print(f"修复后的标签文件已生成：{NEW_LABEL_FILE}")
print(f"标签文件包含 {len(img_names)} 条记录（与图像数量一致）")
