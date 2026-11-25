
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "data/historical/labels").mkdir(parents=True, exist_ok=True)

import gzip
import numpy as np
import os

# -------------------------- 配置路径（关键修正：添加.txt扩展名） --------------------------
# MNIST测试标签二进制文件路径（替换为你的实际路径）
MNIST_TEST_LABEL_PATH = str(ROOT / "t10k-labels-idx1-ubyte.gz")
# 生成的测试标签文件保存路径（添加.txt扩展名，变为具体文件）
TEST_LABEL_FILE = str(ROOT / "data/historical/labels/prefixed_test_labels.txt")  # 原路径是val_labels2（文件夹），现在改为val_labels2.txt（文件）

# -------------------------- 解析二进制标签 --------------------------
def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        # 读取头部信息（修复NumPy弃用警告）
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_labels = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        # 读取标签数据
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

# 提取测试集标签
test_labels = load_mnist_labels(MNIST_TEST_LABEL_PATH)

# -------------------------- 生成测试标签文件 --------------------------
# 先检查目标文件夹是否存在，不存在则创建
save_dir = os.path.dirname(TEST_LABEL_FILE)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"创建文件夹：{save_dir}")

# 生成测试标签文件
with open(TEST_LABEL_FILE, "w", encoding="utf-8") as f:
    for idx, label in enumerate(test_labels):
        # 生成测试图像名（与你的测试集图像命名一致）
        test_img_name = f"test_{idx:04d}.png"  # 4位数字编号，如test_0000.png
        # 写入格式：图像名 类别标签
        f.write(f"{test_img_name} {label}\n")

print(f"MNIST测试标签文件已生成：{TEST_LABEL_FILE}")
print(f"测试标签数量：{len(test_labels)}")
