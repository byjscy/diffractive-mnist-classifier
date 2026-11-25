# -*- coding: utf-8 -*-
"""
Created on Sat Apr 20 16:40:12 2019

@author: ad
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os

LEGACY_DATA = Path(os.environ.get("D2NN_LEGACY_DATA", ROOT / "data/mnist"))


import numpy as np
import torch
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF
import cv2
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image

from matplotlib import patches
import pathlib
from time import time
from scipy.io import loadmat, savemat
import imageio
import cv2
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, DataLoader
import os
# %matplotlib widget
import random
import torchvision.utils as vutils
from scipy.ndimage import gaussian_filter
import torchvision.models as models
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from sklearn.metrics import confusion_matrix, accuracy_score
# 全局变量
wave_length = 532e-9  # 波长（单位：m）
dd = 0.12
distance = (dd, dd, dd, dd, dd, 0.15)  # 层间距（单位：m）
neuron = 8e-6  # 神经元大小（单位：m）
sampling_point = 200  # 单边神经元数目
side_length = neuron * sampling_point


window_expand = 0  # fft窗口扩大



delta_n  = 0.74
mu = 25 * wave_length
sigma_0 = 8 * wave_length
sigma = 8
distance11 = 0.15




#%%自定义数据集

class MyDataset(Dataset):
    def __init__(self, img_dir, label_file, num_classes=10):
        self.img_names = os.listdir(img_dir)
        self.img_paths = [os.path.join(img_dir, name) for name in self.img_names]

        # 读取标签文件
        self.labels = {}
        with open(label_file, 'r') as f:
            for line in f:
                img_name, label = line.strip().split()
                self.labels[img_name] = int(label)

        self.num_classes = num_classes

    def __getitem__(self, idx):
        img_name = self.img_names[idx]  # 获取当前索引下的图像名称
        img_path = self.img_paths[idx]  # 获取当前索引下的图像路径

        # 读取图像
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (200, 200), interpolation=cv2.INTER_LINEAR)

        # 获取对应的标签
        label = self.labels[img_name]

        # 自定义One-hot编码
        label_one_hot = np.zeros(self.num_classes, dtype=np.float32)  # 创建零数组
        label_one_hot[label] = 1.0

        img = img.astype(np.float32) / 255.0  # 将图像像素值缩放到0~1之间
        def pad_to_size(img, target_size = sampling_point):
            h, w = img.shape
            delta_w = target_size - w
            delta_h = target_size - h
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_h - (delta_w // 2)
            values = 0
            new_image = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value = values)
            return new_image

        img = pad_to_size(img)

        img = np.expand_dims(img, axis=0)

        img_tensor = torch.from_numpy(img)
        label_tensor = torch.from_numpy(label_one_hot)

        return img_tensor, label_tensor

    def __len__(self):
        return len(self.img_names)


# 设置样本和标签路径
img_dir = str(LEGACY_DATA / "train/images")  # 样本路径
label_file = str(LEGACY_DATA / "train/labels.txt")  # 标签路径（单个txt文件）

dataset = MyDataset(img_dir, label_file)

# 创建数据加载器对象
dataloader = DataLoader(dataset, batch_size=400, shuffle=True)



#%%光学部分
# 自定义开方函数
def pixel2amplitude(X):
    X = torch.sqrt(X)
    return X
# 预处理
class pre_process(torch.nn.Module):
    """自定义预处理层。"""
    def __init__(self):
        super(pre_process, self).__init__()

    def forward(self, X):
        X = pixel2amplitude(X)
        #X = torch.sigmoid(X) * (2 * np.pi) #相位取值为0~2pi
        #X = torch.exp(1j * X)
        X = torch.nn.functional.pad(X, (window_expand, window_expand, window_expand, window_expand), "constant", 0)
        return X


#相位扩散层
class PhaseDiffuser(torch.nn.Module):
    def __init__(self):
        super(PhaseDiffuser, self).__init__()
        self.mu = mu
        self.sigma_0 = sigma_0
        self.sampling_point = sampling_point
        self.sigma = sigma
        self.delta_n = delta_n
        self.wave_length = wave_length

    def init_diffusers(self):
        #np.random.seed(seed)
        W = np.random.normal(self.mu, self.sigma_0, (self.sampling_point + 2 * window_expand, self.sampling_point + 2 * window_expand))
        D = gaussian_filter(W, sigma=self.sigma)
        phase_diffusion = (0.008 * np.pi / self.wave_length) * self.delta_n * D
        phase_diffusion = np.mod(phase_diffusion, 0.008 * np.pi)
        self.diffusers = torch.nn.Parameter(torch.from_numpy(phase_diffusion).float(), requires_grad=False)

    def forward(self, X):
        self.init_diffusers()  # 在每次调用前重新初始化diffusers
        return X * torch.exp(1j * self.diffusers).to('cuda')


class DiffractionTransmission(torch.nn.Module):
    """衍射传输层，用于计算光场的衍射传输过程 角谱."""

    def __init__(self, D):
        super(DiffractionTransmission, self).__init__()
        self.D = D
        FreqPoint1 = torch.linspace(-1/(2 * neuron), 1/(2 * neuron), sampling_point + 2 * window_expand, device='cuda') # 采样
        FreqPoint2 = torch.linspace(-1/(2 * neuron), 1/(2 * neuron), sampling_point + 2 * window_expand, device='cuda')
        self.fu, self.fv = torch.meshgrid(FreqPoint1, FreqPoint2, indexing='ij')  # 坐标网格

    def sqrt(self, X):
        """自定义开方函数"""
        y = torch.where(X < 0, torch.zeros_like(X), torch.sqrt(X)).to('cuda')
        return y

    def forward(self, X):
        dif = (2 * np.pi/wave_length) * self.sqrt(1-torch.square(wave_length * self.fu)-torch.square(wave_length * self.fv))
        angular_spectrum = torch.fft.fftshift(torch.fft.fft2(X.to('cuda'))) * torch.where(torch.square(wave_length * self.fu)+torch.square(wave_length*self.fv) < 1, 1, 0) * torch.exp(1j * dif * self.D).to('cuda')
        X = torch.fft.ifft2(torch.fft.ifftshift(angular_spectrum)).to('cuda')
        return X
class DiffractionTransmission11(torch.nn.Module):
    """衍射传输层，用于计算光场的衍射传输过程."""

    def __init__(self):
        super(DiffractionTransmission11, self).__init__()

        FreqPoint1 = torch.linspace(-1/(2 * neuron), 1/(2 * neuron), sampling_point + 2 * window_expand, device='cuda') # 频域离散坐标
        FreqPoint2 = torch.linspace(-1/(2 * neuron), 1/(2 * neuron), sampling_point + 2 * window_expand, device='cuda') # 频域离散坐标
        self.fu, self.fv = torch.meshgrid(FreqPoint1, FreqPoint2, indexing='ij')  # 频域离散坐标网格

    def sqrt(self, X):
        """自定义开方函数"""
        y = torch.where(X < 0, torch.zeros_like(X), torch.sqrt(X)).to('cuda')
        return y

    def forward(self, X):
        dif = (2 * np.pi/wave_length) * self.sqrt(1-torch.square(wave_length * self.fu)-torch.square(wave_length * self.fv))
        angular_spectrum = torch.fft.fftshift(torch.fft.fft2(X.to('cuda'))) * torch.where(torch.square(wave_length * self.fu)+torch.square(wave_length*self.fv) < 1, 1, 0) * torch.exp(1j * dif * distance11).to('cuda')
        X = torch.fft.ifft2(torch.fft.ifftshift(angular_spectrum)).to('cuda')
        return X
def param2phase(param):
    """将参数映射到相位值"""
    phase = torch.sigmoid(param) * (2*np.pi)
    return phase

class modulate(torch.nn.Module):
    """光场相位调制层"""
    def __init__(self):
        super(modulate, self).__init__()
        self.M = torch.nn.Parameter(torch.zeros(sampling_point + 2 * window_expand, sampling_point + 2 * window_expand, device='cuda'))  # 创建张量

    def forward(self, X):
        X = X * torch.exp(1j*torch.nn.functional.pad(param2phase(self.M), (0, 0, 0, 0), "constant", 0))
        return X

class after_process(torch.nn.Module):
    """用于获取最终输出光场的后处理。"""
    def __init__(self):
        super(after_process, self).__init__()

    def forward(self, X):
        X = X.abs().square()

        return X
#添加相机
class Detector(nn.Module):
    def __init__(self, num_classes=10):
        super(Detector, self).__init__()
        self.fc = nn.Linear(10, num_classes)  # 10是区域的数量

    def forward(self, x):
        # 假设 x 的形状为 [batch_size, channels, height, width]
        regions = []

        # 定义小区域的起始坐标和大小（以适应你的需求）
        region_coords = [
            (100, 100, 20, 20),  # (y_start, x_start, height, width)
            (100, 200, 20, 20),
            (100, 300, 20, 20),
            (200, 80, 20, 20),
            (200, 160, 20, 20),
            (200, 240, 20, 20),
            (200, 320, 20, 20),
            (300, 100, 20, 20),
            (300, 200, 20, 20),
            (300, 300, 20, 20),

              # 最后一个区域
        ]

        for y_start, x_start, height, width in region_coords:
            region = x[:, :, y_start:y_start + height, x_start:x_start + width]
            avg_intensity = region.mean(dim=(2, 3)).unsqueeze(-1)  # 计算每个区域的平均强度
            regions.append(avg_intensity)

        # 拼接所有区域的平均强度
        output = torch.cat(regions, dim=-1)  # 输出形状为 [batch_size, channels, 10]
        output = output.view(output.size(0), -1)  # 展平为 [batch_size, 10]

        #output = self.fc(output)  # 映射到类别数
        return output

# =============================================================================
# class Softmax(torch.nn.Module):
#     """用于对探测器输出进行Softmax归一化"""
#     def __init__(self):
#         super(Softmax, self).__init__()
#
#     def forward(self, x):
#
#         return torch.nn.functional.softmax(x, dim=-1)
# =============================================================================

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
        #self.softmax = Softmax()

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
        Output = X
        detection_output = self.detector(X)
        #normalized_output = self.softmax(detection_output)

        return detection_output, Output




# 加载到CUDA
integrated_model = D2NN(distance).to('cuda')







#%% 训练部分

size = len(dataloader.dataset)
optimizer = torch.optim.Adam(integrated_model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

def cross_entropy(input, target):
    log_probs = torch.nn.functional.log_softmax(input, dim = 1)
    loss = -torch.sum(target * log_probs) / input.size(0)
    return loss

num_epochs = 50  #训练次数
train_losses = []

for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}\n-------------------------------")

    epoch_loss = 0
    for batch, (img_tensor, label_tensor) in enumerate(dataloader):
        X = img_tensor.float().to('cuda')
        label = label_tensor.float().to('cuda')


        outputs, Output = integrated_model(X)
        loss = cross_entropy(outputs, label)


        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        epoch_loss += loss.item() * X.size(0)

    train_loss = epoch_loss / size
    train_losses.append(train_loss)

    print(f"Training loss: {train_loss:.4f}")


    scheduler.step()
#%%展示训练结果
font_times_new_roman = {'family': 'Times New Roman', 'weight' :'bold', 'size':50}
if batch == len(dataloader) -1 and epoch ==num_epochs -1:
    for i in range(1,10):

        fig, ax = plt.subplots(1, 2, figsize = (8, 4))

        temp = ax[0].imshow(Output[i].cpu().detach().numpy().transpose(1, 2, 0))
        ax[0].set_title('outputimage', fontdict = font_times_new_roman)
        #fig.colorbar(temp,ax=ax[0])


        temp = ax[1].imshow(X[i].cpu().detach().numpy().transpose(1, 2, 0))
        ax[1].set_title('sss', fontdict = font_times_new_roman)


        #fig.colorbar(temp,ax=ax[2])
        #temp = ax[1].imshow(label[i].cpu().detach().numpy().transpose(1, 2, 0))
        #ax[1].set_title('Label', fontdict = font_times_new_roman)
        #fig.colorbar(temp,ax=ax[1])
        #temp = ax[3].imshow((pred_value-label)[i].cpu().detach().numpy().transpose(1, 2, 0))
        #ax[3].set_title('Label')
        #fig.colorbar(temp,ax=ax[3])
# =============================================================================
#         ax = plt.gca()
#         ax.spines['top'].set_linewidth(5)
#         ax.spines['top'].set_color('black')
#         ax.spines['right'].set_linewidth(5)
#         ax.spines['right'].set_color('black')
#         ax.spines['left'].set_linewidth(5)
#         ax.spines['left'].set_color('black')
#         ax.spines['bottom'].set_linewidth(5)
#         ax.spines['bottom'].set_color('black')
# =============================================================================
        for j in range(2):
            ax[j].set_xticks(np.arange(0, 401, 100))
            ax[j].set_yticks(np.arange(0, 401, 100))
            ax[j].tick_params(axis = 'x', labelsize = 15, labelcolor = 'black')
            ax[j].tick_params(axis = 'y', labelsize = 15, labelcolor = 'black')
            plt.setp(ax[j].get_xticklabels(), fontproperties = 'Times New Roman', fontsize = 50, fontweight = 'bold')
            plt.setp(ax[j].get_yticklabels(), fontproperties = 'Times New Roman', fontsize = 50, fontweight = 'bold')

#%% 测试部分
# 加载测试集
img_dir_test = str(LEGACY_DATA / "test/images")  # 测试样本路径
label_file_test = str(LEGACY_DATA / "test/labels.txt")  # 测试标签路径

dataset_test = MyDataset(img_dir_test, label_file_test)
dataloader_test = DataLoader(dataset_test, batch_size=400, shuffle=False)

# 测试模型
all_labels = []
all_preds = []

integrated_model.eval()  # 设置为评估模式

with torch.no_grad():
    for img_tensor, label_tensor in dataloader_test:
        X = img_tensor.float().to('cuda')
        label = label_tensor.float().to('cuda')

        outputs, Output = integrated_model(X)

        # 取预测的类别
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        true_labels = torch.argmax(label, dim=1).cpu().numpy()

        all_labels.extend(true_labels)
        all_preds.extend(preds)

# 计算混淆矩阵
conf_matrix = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, cmap='plasma', fmt='g')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()

# %%计算准确率
accuracy = accuracy_score(all_labels, all_preds)
print(f"Accuracy: {accuracy:.4f}")

# 绘制分类准确率曲线
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.show()

#%% 计算各个分类区域光强百分比
regions_intensity = []
for img_tensor, _ in dataloader_test:
    X = img_tensor.float().to('cuda')
    _, Output = integrated_model(X)

    regions = []
    region_coords = [
        (100, 100, 20, 20),  # (y_start, x_start, height, width)
        (100, 200, 20, 20),
        (100, 300, 20, 20),
        (200, 80, 20, 20),
        (200, 160, 20, 20),
        (200, 240, 20, 20),
        (200, 320, 20, 20),
        (300, 100, 20, 20),
        (300, 200, 20, 20),
        (300, 300, 20, 20),

          # 最后一个区域
    ]
    for y_start, x_start, height, width in region_coords:
        region = Output[:, :, y_start:y_start + height, x_start:x_start + width]
        avg_intensity = region.mean(dim=(2, 3)).cpu().numpy()
        regions.append(avg_intensity)

    regions_intensity.append(np.mean(regions, axis=1))

regions_intensity = np.mean(regions_intensity, axis=0)
print("Regions Intensity Percentage:")
for i, intensity in enumerate(regions_intensity):
    print(f"Region {i + 1}: {intensity:.2%}")
