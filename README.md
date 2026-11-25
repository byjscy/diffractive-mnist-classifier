# 衍射识字 · Diffractive MNIST Classifier

用衍射神经网络（D²NN）识别 MNIST 手写数字。主程序模拟 532 nm 光场的角谱传播和三层可训练相位调制，根据十个探测区域的光强预测数字，训练结束后显示准确率和混淆矩阵。

## 运行环境

本机使用 Windows 和 Conda `DP` 环境。Python 3.9.25，PyTorch 2.7.1+cu118，torchvision 0.22.1+cu118，CUDA 运行时 11.8，显卡为 NVIDIA GeForce RTX 4060 Laptop GPU。程序会优先使用 CUDA，未检测到 CUDA 时使用 CPU。

```powershell
conda create -n d2nn python=3.9.25 -y
conda activate d2nn
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

## 准备数据和运行

将 [MNIST](https://yann.lecun.org/exdb/mnist/) 的四个原始压缩包放到同一个目录。文件名为 `train-images-idx3-ubyte.gz`、`train-labels-idx1-ubyte.gz`、`t10k-images-idx3-ubyte.gz` 和 `t10k-labels-idx1-ubyte.gz`。

在仓库根目录执行以下命令，把示例路径替换为实际的数据目录。脚本会生成官方训练集和测试集对应的 PNG 和标签文件。

```powershell
python scripts/prepare_mnist.py --source "D:/data/MNIST"
python train_d2nn.py
```

主程序默认训练 50 轮，批量大小为 32。训练结束后依次显示评估图。运行参数在 `train_d2nn.py` 中调整。

## 目录

| 路径 | 用途 |
| --- | --- |
| `train_d2nn.py` | 主训练和评估脚本，由原实验 2 整理而来。 |
| `scripts/` | 检查环境、准备 MNIST，以及历史图像和标签处理工具。 |
| `experiments/` | 原实验 1 和早期 D²NN 脚本。 |
| `data/` | 本地生成的数据及原实验保留的数据，公开仓库通过准备脚本重建官方划分。 |

本地整理前已有的图片和标签保存在 `data/historical/`。未生成官方数据时，主程序兼容原来的本地路径布局。历史数据用于复现旧实验，评估时应使用官方独立训练集和测试集。
