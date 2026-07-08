"""
经典文字识别神经网络 — 基于 LeNet-5 改进的 CNN
使用 MNIST 手写数字数据集进行训练和验证

架构: 经典卷积神经网络 (CNN)
- 2 层卷积 + 池化
- 2 层全连接
- Dropout 防过拟合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os


# ============================================================
# 1. 经典 CNN 模型定义
# ============================================================
class OCR_CNN(nn.Module):
    """
    经典文字识别 CNN（基于 LeNet-5 改进）

    输入: 28x28 灰度图
    输出: 10 个类别 (数字 0-9)
    """
    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super(OCR_CNN, self).__init__()

        # ---- 特征提取层 (卷积 + 池化) ----
        self.conv1 = nn.Conv2d(
            in_channels=1,      # 灰度图，单通道
            out_channels=32,    # 32 个卷积核
            kernel_size=3,      # 3x3 卷积核
            stride=1,
            padding=1           # same padding
        )
        self.bn1 = nn.BatchNorm2d(32)  # 批归一化，加速收敛

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # 2x2 最大池化

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # ---- 分类层 (全连接) ----
        # 经过 2 次池化后: 28 -> 14 -> 7
        # 特征图尺寸: 128 × 7 × 7 = 6272
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

        self.dropout = nn.Dropout(dropout)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1: Conv -> BN -> ReLU -> Pool
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # Block 2: Conv -> BN -> ReLU -> Pool
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Block 3: Conv -> BN -> ReLU
        x = F.relu(self.bn3(self.conv3(x)))

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层 + Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x


# ============================================================
# 2. 数据加载
# ============================================================
def get_data_loaders(data_dir: str = "./data", batch_size: int = 128):
    """
    下载并加载 MNIST 数据集

    MNIST: 70,000 张 28×28 手写数字灰度图
    - 训练集: 60,000 张
    - 测试集: 10,000 张
    - 类别: 0-9 共 10 类
    """
    # 数据预处理
    transform_train = transforms.Compose([
        transforms.RandomRotation(degrees=10),   # 随机旋转 ±10°
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 随机平移
        transforms.ToTensor(),                    # 转 Tensor + 归一化到 [0,1]
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 标准均值/标准差
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 下载数据集
    print("正在下载/加载 MNIST 数据集...")
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )

    print(f"训练集: {len(train_dataset)} 张 | 测试集: {len(test_dataset)} 张")
    return train_loader, test_loader


# ============================================================
# 3. 训练 & 验证函数
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="训练中", ncols=100)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{running_loss / (pbar.n + 1):.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    return running_loss / len(loader), 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在测试集上评估模型"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="评估中", ncols=100):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return (
        running_loss / len(loader),
        100. * correct / total,
        np.array(all_preds),
        np.array(all_labels)
    )


# ============================================================
# 4. 可视化函数
# ============================================================
def plot_training_curves(history: dict, save_path: str = "training_curves.png"):
    """绘制训练曲线"""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss', markersize=4)
    axes[0].plot(epochs, history['test_loss'], 'r-s', label='Test Loss', markersize=4)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Accuracy', markersize=4)
    axes[1].plot(epochs, history['test_acc'], 'r-s', label='Test Accuracy', markersize=4)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Annotate best accuracy
    best_epoch = np.argmax(history['test_acc']) + 1
    best_acc = max(history['test_acc'])
    axes[1].annotate(
        f'Best: {best_acc:.2f}% (Epoch {best_epoch})',
        xy=(best_epoch, best_acc),
        xytext=(best_epoch + 0.5, best_acc - 0.5),
        fontsize=10, color='green',
        arrowprops=dict(arrowstyle='->', color='green')
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"训练曲线已保存至: {save_path}")


def visualize_predictions(model, test_loader, device, num_samples: int = 25):
    """可视化模型预测结果"""
    model.eval()

    # 获取一批数据
    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples], labels[:num_samples]
    images_gpu = images.to(device)

    with torch.no_grad():
        outputs = model(images_gpu)
        _, preds = outputs.max(1)

    images = images.cpu()
    preds = preds.cpu()

    # 绘图
    rows = int(np.sqrt(num_samples))
    fig, axes = plt.subplots(rows, rows, figsize=(10, 10))
    axes = axes.flatten()

    # 反归一化用于显示
    mean, std = 0.1307, 0.3081
    for i in range(num_samples):
        img = images[i].squeeze() * std + mean  # 反归一化
        axes[i].imshow(img, cmap='gray')
        color = 'green' if preds[i] == labels[i] else 'red'
        axes[i].set_title(f'Pred: {preds[i].item()}', color=color, fontsize=10)
        axes[i].axis('off')

    plt.suptitle('Model Predictions (Green=Correct, Red=Wrong)', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("predictions_sample.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("预测样例已保存至: predictions_sample.png")


def plot_confusion_matrix(preds, labels, num_classes=10, save_path="confusion_matrix.png"):
    """绘制混淆矩阵"""
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(num_classes),
                yticklabels=range(num_classes))
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")


# ============================================================
# 5. 主训练流程
# ============================================================
def main():
    # ---- 配置 ----
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    EPOCHS = 15
    DATA_DIR = "./data"
    MODEL_SAVE_PATH = "ocr_cnn_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- 数据 ----
    train_loader, test_loader = get_data_loaders(DATA_DIR, BATCH_SIZE)

    # ---- 模型 ----
    model = OCR_CNN(num_classes=10, dropout=0.5).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")
    print(model)

    # ---- 损失函数 & 优化器 ----
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # ---- 训练 ----
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }
    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f"开始训练 | Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{EPOCHS} ---")

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        scheduler.step()

        # 评估
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)

        # 保存历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"训练 Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"测试 Loss: {test_loss:.4f} | Acc: {test_acc:.2f}%")

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'history': history,
            }, MODEL_SAVE_PATH)
            print(f"[SAVED] 最佳模型已保存 ({test_acc:.2f}%)")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"训练完成! 总耗时: {total_time // 60:.0f}分{total_time % 60:.0f}秒")
    print(f"最佳测试准确率: {best_acc:.2f}%")
    print(f"{'='*60}")

    # ---- 可视化 ----
    # 1. 训练曲线
    plot_training_curves(history)

    # 2. 预测样例
    visualize_predictions(model, test_loader, device)

    # 3. 混淆矩阵（使用最佳模型）
    print("\n正在生成混淆矩阵...")
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    _, final_acc, all_preds, all_labels = evaluate(model, test_loader, criterion, device)
    print(f"最终测试准确率: {final_acc:.2f}%")

    try:
        plot_confusion_matrix(all_preds, all_labels)
    except ImportError:
        print("提示: 安装 seaborn 和 scikit-learn 可生成混淆矩阵")
        print("pip install seaborn scikit-learn")

    print("\n[DONE] 所有任务完成!")
    print(f"生成的文件: {MODEL_SAVE_PATH}, training_curves.png, predictions_sample.png")


if __name__ == "__main__":
    main()
