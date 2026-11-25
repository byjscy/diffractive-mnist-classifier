# -*- coding: utf-8 -*-
"""
修复后的衍射神经网络分类代码
解决了坐标越界、逻辑错误、设备兼容等问题
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

import numpy as np
import torch
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import cv2
import matplotlib.pyplot as plt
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

# 全局变量配置
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
wave_length = 532e-9  # 波长（m）
dd = 0.12
distance = (dd, dd, dd, dd, dd, 0.15)  # 层间距（m）
neuron = 8e-6  # 神经元大小（m）
sampling_point = 200  # 单边神经元数目
side_length = neuron * sampling_point
window_expand = 0  # fft窗口扩大
delta_n = 0.74
mu = 25 * wave_length
sigma_0 = 8 * wave_length
sigma = 8
distance11 = 0.15

# 设备自动判断（核心修复：解决CUDA硬编码问题）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# =============================================================================
# 1. 自定义数据集（修复填充逻辑、路径硬编码问题）
# =============================================================================
class MyDataset(Dataset):
    def __init__(self, img_dir, label_file, num_classes=10, target_size=sampling_point):
        self.img_dir = img_dir
        self.label_file = label_file
        self.num_classes = num_classes
        self.target_size = target_size

        # 读取图像列表并过滤有效图像
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not self.img_names:
            raise ValueError("图像目录中未找到有效图像文件")

        # 读取标签文件
        self.labels = {}
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    img_name, label = line.strip().split()
                    self.labels[img_name] = int(label)
        except Exception as e:
            raise FileNotFoundError(f"标签文件读取失败: {e}")

        # 检查标签与图像匹配
        missing_labels = [f for f in self.img_names if f not in self.labels]
        if missing_labels:
            raise ValueError(f"以下图像无对应标签: {missing_labels}")

    def pad_to_size(self, img):
        """修复填充逻辑：用delta_w计算左右填充"""
        h, w = img.shape
        delta_w = self.target_size - w
        delta_h = self.target_size - h
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)  # 修复：用delta_w代替delta_h
        new_image = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        return new_image

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # 读取图像（添加异常处理）
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"图像读取失败: {img_path}")
        except Exception as e:
            raise RuntimeError(f"读取图像{img_path}时出错: {e}")

        # 预处理
        img = cv2.resize(img, (200, 200), interpolation=cv2.INTER_LINEAR)
        img = self.pad_to_size(img)
        img = img.astype(np.float32) / 255.0  # 归一化到0~1
        img = np.expand_dims(img, axis=0)  # 增加通道维度

        # 标签one-hot编码
        label = self.labels[img_name]
        label_one_hot = np.zeros(self.num_classes, dtype=np.float32)
        label_one_hot[label] = 1.0

        # 转换为张量
        img_tensor = torch.from_numpy(img).to(device)
        label_tensor = torch.from_numpy(label_one_hot).to(device)

        return img_tensor, label_tensor

    def __len__(self):
        return len(self.img_names)


# 使用官方划分；保留本地历史数据的加载方式。
mnist = ROOT / "data/mnist"
if mnist.exists():
    img_dir = mnist / "train/images"
    label_file = mnist / "train/labels.txt"
    test_img_dir = mnist / "test/images"
    test_label_file = mnist / "test/labels.txt"
else:
    img_dir = str(ROOT / "data/historical/mnist_test_images")
    label_file = str(ROOT / "data/historical/labels/mnist_test_labels.txt")
    test_img_dir = str(ROOT / "data/historical/sample_test_images")
    test_label_file = str(ROOT / "data/historical/labels/sample_test_labels.txt")

# 初始化数据集和数据加载器
try:
    train_dataset = MyDataset(img_dir, label_file)
    test_dataset = MyDataset(test_img_dir, test_label_file)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)  # 减小batch_size，避免显存溢出
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(f"训练集大小: {len(train_dataset)}, 测试集大小: {len(test_dataset)}")
except Exception as e:
    raise RuntimeError("数据集初始化失败，请先运行 scripts/prepare_mnist.py") from e


# =============================================================================
# 2. 光学层模块（修复相位扩散层、衍射传输层逻辑）
# =============================================================================
# 自定义开方函数
def pixel2amplitude(X):
    """将光强转换为振幅（I=A² → A=√I）"""
    return torch.sqrt(X + 1e-8)  # 加小值避免0开方


# 预处理层
class PreProcess(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        X = pixel2amplitude(X)
        # 零填充扩展窗口
        X = F.pad(X, (window_expand, window_expand, window_expand, window_expand), "constant", 0)
        return X


# 相位扩散层（修复动态初始化问题）
class PhaseDiffuser(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu = mu
        self.sigma_0 = sigma_0
        self.sampling_point = sampling_point
        self.sigma = sigma
        self.delta_n = delta_n
        self.wave_length = wave_length
        self.init_diffusers()  # 仅初始化一次

    def init_diffusers(self):
        """初始化相位扩散参数（固定，不参与训练）"""
        size = self.sampling_point + 2 * window_expand
        W = np.random.normal(self.mu, self.sigma_0, (size, size))
        D = gaussian_filter(W, sigma=self.sigma)
        phase_diffusion = (0.008 * np.pi / self.wave_length) * self.delta_n * D
        phase_diffusion = np.mod(phase_diffusion, 0.008 * np.pi)
        # 转换为张量并移至指定设备
        self.diffusers = torch.nn.Parameter(
            torch.from_numpy(phase_diffusion).float().to(device),
            requires_grad=False  # 固定参数，不参与训练
        )

    def forward(self, X):
        """对光场施加随机相位扩散"""
        return X * torch.exp(1j * self.diffusers)


# 衍射传输层（角谱法，修复数值稳定性）
class DiffractionTransmission(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.D = D  # 传输距离
        self.wave_length = wave_length
        self.neuron = neuron
        self.size = sampling_point + 2 * window_expand

        # 生成频域坐标网格（移至指定设备）
        freq = torch.linspace(-1 / (2 * self.neuron), 1 / (2 * self.neuron), self.size, device=device)
        self.fu, self.fv = torch.meshgrid(freq, freq, indexing='ij')

    def safe_sqrt(self, X):
        """安全开方，避免负数"""
        return torch.sqrt(torch.clamp(X, min=1e-8))

    def forward(self, X):
        """角谱法计算光场衍射传输"""
        # 1. 傅里叶变换得到角谱
        angular_spectrum = torch.fft.fftshift(torch.fft.fft2(X))
        # 2. 计算传输因子
        freq_sq = (self.wave_length * self.fu) ** 2 + (self.wave_length * self.fv) ** 2
        valid_mask = freq_sq < 1  # 有效频率掩码（避免根号内为负）
        dif = (2 * np.pi / self.wave_length) * self.safe_sqrt(1 - freq_sq)
        transfer = torch.exp(1j * dif * self.D) * valid_mask.float()  # 传输因子
        # 3. 应用传输因子并逆傅里叶变换
        angular_spectrum = angular_spectrum * transfer
        X = torch.fft.ifft2(torch.fft.ifftshift(angular_spectrum))
        return X


# 相位调制层（可学习）
class PhaseModulate(nn.Module):
    """可学习的相位调制层，输出相位范围0~2π"""

    def __init__(self):
        super().__init__()
        size = sampling_point + 2 * window_expand
        # 初始化相位参数（初始为0）
        self.M = nn.Parameter(torch.zeros(size, size, device=device), requires_grad=True)

    def forward(self, X):
        phase = torch.sigmoid(self.M) * 2 * np.pi  # 映射到0~2π
        return X * torch.exp(1j * phase)


# 后处理层（光强计算）
class PostProcess(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        """计算光强（振幅平方）"""
        return X.abs().square()


# 探测器层（修复坐标越界、添加分类头）
class Detector(nn.Module):
    def __init__(self, num_classes=10, num_regions=10):
        super().__init__()
        self.num_regions = num_regions
        self.num_classes = num_classes
        # 修复：调整区域坐标到200×200范围内（window_expand=0时，图像尺寸为200×200）
        self.region_coords = [
            (40, 40, 20, 20), (40, 100, 20, 20), (40, 160, 20, 20),
            (100, 20, 20, 20), (100, 80, 20, 20), (100, 140, 20, 20), (100, 180, 20, 20),
            (160, 40, 20, 20), (160, 100, 20, 20), (160, 160, 20, 20),
        ]
        # 分类头：将区域特征映射到类别数
        self.fc = nn.Sequential(
            nn.Linear(self.num_regions, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_classes)
        ).to(device)

    def forward(self, x):
        """提取区域光强特征并分类"""
        regions = []
        for y_start, x_start, h, w in self.region_coords:
            # 确保区域不越界
            y_end = min(y_start + h, x.shape[2])
            x_end = min(x_start + w, x.shape[3])
            region = x[:, :, y_start:y_end, x_start:x_end]
            avg_intensity = region.mean(dim=(2, 3))  # 计算区域平均光强
            regions.append(avg_intensity)

        # 拼接特征并分类
        features = torch.cat(regions, dim=1)  # [batch_size, num_regions]
        output = self.fc(features)  # [batch_size, num_classes]
        return output, features


# =============================================================================
# 3. 衍射神经网络模型
# =============================================================================
class D2NN(nn.Module):
    """衍射神经网络（Diffractive Deep Neural Network）"""

    def __init__(self, distance, num_classes=10):
        super().__init__()
        self.pre_process = PreProcess().to(device)
        self.phase_diffuser = PhaseDiffuser().to(device)
        # 衍射传输层（对应不同层间距）
        self.trans0 = DiffractionTransmission(distance[0]).to(device)
        self.trans1 = DiffractionTransmission(distance[1]).to(device)
        self.trans2 = DiffractionTransmission(distance[2]).to(device)
        self.trans3 = DiffractionTransmission(distance[3]).to(device)
        # 可学习相位调制层
        self.mod1 = PhaseModulate().to(device)
        self.mod2 = PhaseModulate().to(device)
        self.mod3 = PhaseModulate().to(device)
        # 后处理和探测器
        self.post_process = PostProcess().to(device)
        self.detector = Detector(num_classes=num_classes).to(device)

    def forward(self, X):
        """前向传播：光学传输 + 特征提取 + 分类"""
        # 预处理
        x = self.pre_process(X)
        # 光学衍射传输
        x = self.trans0(x)
        x = self.phase_diffuser(x)
        x = self.trans1(x)
        x = self.mod1(x)
        x = self.trans2(x)
        x = self.mod2(x)
        x = self.trans3(x)
        x = self.mod3(x)
        # 后处理（光强计算）
        intensity = self.post_process(x)
        # 探测器提取特征并分类
        pred, features = self.detector(intensity)
        return pred, intensity, features


# 初始化模型
model = D2NN(distance, num_classes=10).to(device)
print("模型初始化完成")

# =============================================================================
# 4. 训练流程（优化学习率、损失函数、梯度裁剪）
# =============================================================================
# 训练配置
num_epochs = 50  # 减少训练轮数，根据实际效果调整
lr = 1e-3  # 降低学习率，避免震荡
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)  # 学习率衰减
criterion = nn.CrossEntropyLoss()  # 使用PyTorch内置交叉熵损失，更稳定
train_losses = []
train_accs = []


def train_one_epoch(model, loader, optimizer, criterion, epoch):
    """单轮训练"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (imgs, labels) in enumerate(loader):
        # 前向传播
        preds, _, _ = model(imgs)
        # 计算损失（labels为one-hot，需转换为类别索引）
        label_indices = torch.argmax(labels, dim=1)
        loss = criterion(preds, label_indices)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪，避免爆炸
        optimizer.step()

        # 统计指标
        total_loss += loss.item()
        pred_indices = torch.argmax(preds, dim=1)
        correct += (pred_indices == label_indices).sum().item()
        total += labels.size(0)

        # 打印批次信息
        if (batch_idx + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{num_epochs}], Batch [{batch_idx + 1}/{len(loader)}], Loss: {loss.item():.4f}, Acc: {correct / total:.4f}")

    # 计算本轮指标
    avg_loss = total_loss / len(loader)
    avg_acc = correct / total
    train_losses.append(avg_loss)
    train_accs.append(avg_acc)
    print(f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {avg_loss:.4f}, Train Acc: {avg_acc:.4f}")
    return avg_loss, avg_acc


# 开始训练
print("开始训练...")
for epoch in range(num_epochs):
    train_one_epoch(model, train_loader, optimizer, criterion, epoch)
    scheduler.step()  # 学习率衰减


# =============================================================================
# 5. 测试与评估（修复混淆矩阵、光强百分比计算）
# =============================================================================
def evaluate_model(model, loader, criterion):
    """模型评估"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_regions = []

    with torch.no_grad():
        for imgs, labels in loader:
            preds, intensity, features = model(imgs)
            label_indices = torch.argmax(labels, dim=1)
            loss = criterion(preds, label_indices)

            # 统计损失和准确率
            total_loss += loss.item()
            pred_indices = torch.argmax(preds, dim=1)
            correct += (pred_indices == label_indices).sum().item()
            total += labels.size(0)

            # 保存预测和标签
            all_preds.extend(pred_indices.cpu().numpy())
            all_labels.extend(label_indices.cpu().numpy())
            all_regions.extend(features.cpu().numpy())

    # 计算评估指标
    avg_loss = total_loss / len(loader)
    avg_acc = correct / total
    conf_mat = confusion_matrix(all_labels, all_preds)
    region_intensity = np.mean(all_regions, axis=0)  # 各区域平均光强
    region_percent = region_intensity / np.sum(region_intensity) * 100  # 光强百分比

    return avg_loss, avg_acc, conf_mat, region_percent


# 测试模型
test_loss, test_acc, conf_mat, region_percent = evaluate_model(model, test_loader, criterion)
print(f"测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}")

# 绘制混淆矩阵
plt.figure(figsize=(10, 8))
sns.heatmap(conf_mat, annot=True, cmap="Blues", fmt="d", xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# 绘制训练曲线
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label="Train Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy Curve")
plt.legend()
plt.show()

# 打印区域光强百分比
print("各分类区域光强百分比:")
for i, percent in enumerate(region_percent):
    print(f"区域 {i + 1}: {percent:.2f}%")


# =============================================================================
# 6. 结果可视化（修复变量作用域问题）
# =============================================================================
def visualize_results(model, loader):
    """可视化模型输出的光强分布和输入图像"""
    model.eval()
    with torch.no_grad():
        imgs, labels = next(iter(loader))
        preds, intensity, _ = model(imgs)
        # 取前5个样本可视化
        for i in range(min(5, len(imgs))):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
            # 输入图像
            ax1.imshow(imgs[i].cpu().squeeze().numpy(), cmap="gray")
            ax1.set_title(f"Input Image (Label: {torch.argmax(labels[i]).item()})")
            ax1.axis("off")
            # 输出光强分布
            ax2.imshow(intensity[i].cpu().squeeze().numpy(), cmap="viridis")
            ax2.set_title(f"Output Intensity (Pred: {torch.argmax(preds[i]).item()})")
            ax2.axis("off")
            plt.show()


# 可视化结果
visualize_results(model, test_loader)
