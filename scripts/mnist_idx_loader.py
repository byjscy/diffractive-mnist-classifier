
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import gzip
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -------------------------- 1. 解析MNIST二进制文件（修复NumPy警告） --------------------------
def load_mnist_images(file_path):
    with gzip.open(file_path, 'rb') as f:
        # 修复：提取数组的第0个元素（[0]），再转int
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_images = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        rows = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        cols = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols)
    return data


def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        # 修复：提取数组的第0个元素（[0]），再转int
        magic = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        num_labels = int(np.frombuffer(f.read(4), dtype=np.uint32).byteswap()[0])
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


# -------------------------- 2. 自定义D2NN数据集类（确保标签为Long类型） --------------------------
class D2NNMNISTDataset(Dataset):
    def __init__(self, img_path, label_path, transform=None):
        self.images = load_mnist_images(img_path)  # (N,28,28) uint8
        self.labels = load_mnist_labels(label_path)  # (N,) uint8
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 单样本处理
        img = self.images[idx].astype(np.float32) / 255.0  # 光强归一化
        img = np.sqrt(img)  # 转换为光场振幅
        label = self.labels[idx]  # numpy.uint8类型

        # 应用尺寸/填充变换
        if self.transform:
            img = self.transform(img)

        # 确保标签为int64（Long）类型（关键修复）
        label = torch.tensor(label, dtype=torch.long)

        return img, label


# -------------------------- 3. 定义D2NN专属变换 --------------------------
d2nn_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((200, 200), transforms.InterpolationMode.BILINEAR),
    # transforms.Pad(padding=10, fill=0),  # 可选填充
    transforms.ToTensor()  # 输出(1,200,200)张量，值域[0,1]
])

# -------------------------- 4. 生成模型输入的样本和标签张量 --------------------------
# 文件路径（替换为你的实际路径）
TRAIN_IMG_PATH = str(ROOT / "train-images-idx3-ubyte.gz")
TRAIN_LABEL_PATH = str(ROOT / "train-labels-idx1-ubyte.gz")
BATCH_SIZE = 400

# 构建数据集和加载器
dataset = D2NNMNISTDataset(TRAIN_IMG_PATH, TRAIN_LABEL_PATH, transform=d2nn_transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 遍历加载器，得到模型训练所需的张量
for batch_idx, (img_tensor, label_tensor) in enumerate(dataloader):
    # 迁移到GPU
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
        label_tensor = label_tensor.cuda()
        # 此时label_tensor已是LongTensor，可直接用one_hot
        label_onehot = torch.nn.functional.one_hot(label_tensor, num_classes=10).float().cuda()

    # 输出格式验证
    print(f"批次{batch_idx}：")
    print(
        f"样本张量：形状{img_tensor.shape}，设备{img_tensor.device}，值域[{img_tensor.min():.4f}, {img_tensor.max():.4f}]")
    print(f"标签张量：形状{label_tensor.shape}，类型{label_tensor.dtype}")
    print(f"One-hot标签：形状{label_onehot.shape}，设备{label_onehot.device}")

    # 仅演示第一个批次
    break
