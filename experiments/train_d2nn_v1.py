# -*- coding: utf-8 -*-

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import torch
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F
import cv2
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
from matplotlib import patches
import pathlib
from time import time
from scipy.io import loadmat, savemat
import imageio
from torch.utils.data import Dataset, DataLoader
import os
import random
import torchvision.utils as vutils
from scipy.ndimage import gaussian_filter
import torchvision.models as models
from sklearn.metrics import confusion_matrix, accuracy_score
import gzip
import numpy as np
import os

# 配置路径
MNIST_TEST_LABEL_PATH = str(ROOT / "t10k-labels-idx1-ubyte.gz")  # MNIST测试集标签文件
TEST_IMG_DIR = str(ROOT / "data/historical/sample_test_images")
NEW_TEST_LABEL_FILE = str(ROOT / "data/historical/labels/sample_test_labels.txt")
IMAGE_EXTENSIONS = ('.jpg', '.png')

# 解析MNIST测试集标签
with gzip.open(MNIST_TEST_LABEL_PATH, 'rb') as f:
    mnist_test_labels = np.frombuffer(f.read(), np.uint8, offset=8)

# 获取测试集图像名并按编号排序
test_img_names = [f for f in os.listdir(TEST_IMG_DIR) if f.lower().endswith(IMAGE_EXTENSIONS)]
# 按图像名中的数字编号排序（确保与MNIST标签顺序一致）
test_img_names.sort(key=lambda x: int(''.join([c for c in x if c.isdigit()])))

# 生成标签文件
with open(NEW_TEST_LABEL_FILE, 'w', encoding='utf-8') as f:
    for idx, img_name in enumerate(test_img_names):
        if idx < len(mnist_test_labels):
            f.write(f"{img_name} {mnist_test_labels[idx]}\n")
        else:
            print(f"警告：图像{img_name}超出MNIST测试集标签数量，跳过")

print(f"成功 MNIST测试集标签文件已生成：{NEW_TEST_LABEL_FILE}")
print(f"匹配 {min(len(test_img_names), len(mnist_test_labels))} 条图像-标签！")

# 解决潜在的库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


# 全局参数配置
class Config:
    wave_length = 532e-9  # 波长（单位：m）
    dd = 0.12
    distance = (dd, dd, dd, dd, dd, 0.15)  # 层间距（单位：m）
    neuron = 8e-6  # 神经元大小（单位：m）
    sampling_point = 200  # 单边神经元数目
    side_length = neuron * sampling_point
    window_expand = 0  # fft窗口扩大
    delta_n = 0.74
    mu = 25 * wave_length
    sigma_0 = 8 * wave_length
    sigma = 8
    distance11 = 0.15
    num_classes = 10
    batch_size = 32  # 减小批次大小，避免显存溢出
    lr = 0.001  # 降低学习率
    num_epochs = 100  # 适当减少 epochs 便于测试


config = Config()


# 自定义数据集
class MyDataset(Dataset):
    def __init__(self, img_dir, label_file, train=True):
        self.img_dir = img_dir
        self.train = train
        # 1. 获取所有有效图像名
        IMAGE_EXTENSIONS = ('.jpg', '.png', '.jpeg', '.bmp')
        self.all_img_names = [f for f in os.listdir(img_dir) if f.lower().endswith(IMAGE_EXTENSIONS)]
        if not self.all_img_names:
            raise ValueError(f"图像文件夹{img_dir}中无有效图像")

        # 2. 读取标签文件
        self.label_map = {}
        with open(label_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    img_name, label = line.split()
                    self.label_map[img_name] = int(label)
                except:
                    print(f"跳过无效标签行：{line}")

        # 3. 只保留有标签的图像（核心：避免KeyError）
        self.valid_img_names = [img for img in self.all_img_names if img in self.label_map]
        if not self.valid_img_names:
            raise ValueError(f"失败 {img_dir} 中没有图像与标签匹配！")

        # 打印匹配信息，便于排查
        print(f"成功 数据集初始化完成（{'训练集' if train else '测试集'}）：")
        print(
            f"   - 图像总数：{len(self.all_img_names)}，标签总数：{len(self.label_map)}，有效样本数：{len(self.valid_img_names)}")

    def __getitem__(self, idx):
        # 仅使用有标签的图像名，不会报KeyError
        img_name = self.valid_img_names[idx]
        label = self.label_map[img_name]  # 此时键一定存在
        img_path = os.path.join(self.img_dir, img_name)

        # 图像预处理逻辑
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像：{img_path}")
        img = cv2.resize(img, (config.sampling_point, config.sampling_point), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.sqrt(img)

        # 填充处理
        def pad_to_size(img, target_size=config.sampling_point + 2 * config.window_expand):
            h, w = img.shape
            delta_w = target_size - w
            delta_h = target_size - h
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)
            return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img = pad_to_size(img)
        img = np.expand_dims(img, axis=0)

        # 标签转one-hot
        label_one_hot = np.zeros(config.num_classes, dtype=np.float32)
        label_one_hot[label] = 1.0

        return torch.from_numpy(img), torch.from_numpy(label_one_hot)

    def __len__(self):
        return len(self.valid_img_names)


# 光学部分模块
class pre_process(torch.nn.Module):
    """自定义预处理层"""

    def __init__(self):
        super(pre_process, self).__init__()

    def forward(self, X):
        X = torch.sqrt(X)  # 转换为振幅
        X = F.pad(X, (config.window_expand, config.window_expand,
                      config.window_expand, config.window_expand), "constant", 0)
        return X


class PhaseDiffuser(torch.nn.Module):
    """相位扩散层"""

    def __init__(self):
        super(PhaseDiffuser, self).__init__()
        self.size = config.sampling_point + 2 * config.window_expand
        self.init_diffusers()  # 只初始化一次，避免每次前向传播重置

    def init_diffusers(self):
        """初始化扩散器参数"""
        W = np.random.normal(config.mu, config.sigma_0, (self.size, self.size))
        D = gaussian_filter(W, sigma=config.sigma)
        phase_diffusion = (0.008 * np.pi / config.wave_length) * config.delta_n * D
        phase_diffusion = np.mod(phase_diffusion, 0.008 * np.pi)
        self.diffusers = torch.nn.Parameter(
            torch.from_numpy(phase_diffusion).float().to('cuda'),
            requires_grad=False
        )

    def forward(self, X):
        return X * torch.exp(1j * self.diffusers)


class DiffractionTransmission(torch.nn.Module):
    """衍射传输层 - 角谱方法"""

    def __init__(self, D):
        super(DiffractionTransmission, self).__init__()
        self.D = D
        self.size = config.sampling_point + 2 * config.window_expand

        # 预计算频域坐标
        FreqPoint = torch.linspace(-1 / (2 * config.neuron), 1 / (2 * config.neuron),
                                   self.size, device='cuda')
        self.fu, self.fv = torch.meshgrid(FreqPoint, FreqPoint, indexing='ij')

    def sqrt(self, X):
        """安全开方函数"""
        return torch.where(X < 0, torch.zeros_like(X), torch.sqrt(X))

    def forward(self, X):
        # 计算角谱
        dif = (2 * np.pi / config.wave_length) * self.sqrt(
            1 - torch.square(config.wave_length * self.fu) -
            torch.square(config.wave_length * self.fv)
        )

        # 傅里叶变换与传播
        angular_spectrum = torch.fft.fftshift(torch.fft.fft2(X)) * \
                           torch.where(torch.square(config.wave_length * self.fu) +
                                       torch.square(config.wave_length * self.fv) < 1, 1, 0) * \
                           torch.exp(1j * dif * self.D)

        return torch.fft.ifft2(torch.fft.ifftshift(angular_spectrum))


class modulate(torch.nn.Module):
    """光场相位调制层"""

    def __init__(self):
        super(modulate, self).__init__()
        self.size = config.sampling_point + 2 * config.window_expand
        self.M = torch.nn.Parameter(
            torch.zeros(self.size, self.size, device='cuda'),
            requires_grad=True  # 可训练参数
        )

    def forward(self, X):
        phase = torch.sigmoid(self.M) * (2 * np.pi)  # 映射到0~2π
        return X * torch.exp(1j * phase)


class after_process(torch.nn.Module):
    """后处理层，计算光强"""

    def forward(self, X):
        return X.abs().square()


class Detector(nn.Module):
    """探测器层，提取区域光强"""

    def __init__(self):
        super(Detector, self).__init__()
        self.num_regions = 10
        # 根据图像大小调整区域坐标（避免索引越界）
        self.region_coords = self._get_valid_regions()
        self.fc = nn.Linear(self.num_regions, config.num_classes)

    def _get_valid_regions(self):
        """计算有效的区域坐标，确保不超出图像范围"""
        size = config.sampling_point + 2 * config.window_expand
        region_size = 20
        step = (size - region_size) // 4  # 均匀分布

        coords = []
        for i in range(2):
            for j in range(5):
                y = i * step * 2 + step
                x = j * step
                coords.append((y, x, region_size, region_size))
        return coords[:self.num_regions]  # 取前10个区域

    def forward(self, x):
        regions = []
        for y_start, x_start, height, width in self.region_coords:
            # 确保区域在有效范围内
            y_end = min(y_start + height, x.shape[2])
            x_end = min(x_start + width, x.shape[3])
            region = x[:, :, y_start:y_end, x_start:x_end]
            avg_intensity = region.mean(dim=(2, 3))
            regions.append(avg_intensity)

        output = torch.cat(regions, dim=1)
        return self.fc(output)


class D2NN(torch.nn.Module):
    """光学神经网络模型"""

    def __init__(self, distance):
        super(D2NN, self).__init__()
        self.pre_process = pre_process()
        self.transin0 = DiffractionTransmission(distance[0])
        self.phase_diffuser = PhaseDiffuser()
        self.transin1 = DiffractionTransmission(distance[0])
        self.modulate1 = modulate()
        self.transin2 = DiffractionTransmission(distance[1])
        self.modulate2 = modulate()
        self.transin3 = DiffractionTransmission(distance[2])
        self.modulate3 = modulate()
        self.after_process = after_process()
        self.detector = Detector()

    def forward(self, X):
        X = self.pre_process(X)
        X = self.transin0(X)
        X = self.phase_diffuser(X)
        X = self.transin1(X)
        X = self.modulate1(X)
        X = self.transin2(X)
        X = self.modulate2(X)
        X = self.transin3(X)
        X = self.modulate3(X)
        X = self.after_process(X)
        detection_output = self.detector(X)
        return detection_output, X


def main():
    # 训练集配置
    img_dir = str(ROOT / "data/historical/mnist_test_images")
    label_file = str(ROOT / "data/historical/labels/mnist_test_labels_fixed.txt")
    dataset = MyDataset(img_dir, label_file, train=True)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)

    # 测试集配置（修正标签文件路径）
    img_dir_test = str(ROOT / "data/historical/sample_test_images")
    # 关键：替换为实际生成的测试集标签文件
    label_file_test = str(ROOT / "data/historical/labels/sample_test_labels.txt")
    dataset_test = MyDataset(img_dir_test, label_file_test, train=False)  # 标记为测试集
    dataloader_test = DataLoader(dataset_test, batch_size=config.batch_size, shuffle=False, num_workers=2)

    # 模型初始化
    model = D2NN(config.distance).to('cuda')

    # 优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    criterion = nn.CrossEntropyLoss()  # 使用内置交叉熵损失

    # 训练过程
    train_losses = []
    for epoch in range(config.num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch, (imgs, labels) in enumerate(dataloader):
            imgs = imgs.float().to('cuda')
            labels = labels.float().to('cuda')
            true_labels = torch.argmax(labels, dim=1)  # 转换为类别索引

            # 前向传播
            outputs, _ = model(imgs)
            loss = criterion(outputs, true_labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * imgs.size(0)
            if batch % 10 == 0:
                print(f"Batch {batch}/{len(dataloader)}, Loss: {loss.item():.4f}")

        # 计算平均损失
        avg_loss = epoch_loss / len(dataset)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch + 1}/{config.num_epochs}, Loss: {avg_loss:.4f}")
        scheduler.step()

    # 测试模型
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for imgs, labels in dataloader_test:
            imgs = imgs.float().to('cuda')
            labels = labels.float().to('cuda')
            true_labels = torch.argmax(labels, dim=1).cpu().numpy()

            outputs, _ = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_labels.extend(true_labels)
            all_preds.extend(preds)

    # 计算准确率
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {accuracy:.4f}")

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    conf_matrix = confusion_matrix(all_labels, all_preds)
    sns.heatmap(conf_matrix, annot=True, cmap='plasma', fmt='g')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.show()

    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
