import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================================
# 1. 模型定义 (需与 server.py 保持一致)
# ==========================================
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        
        # 保持与 server.py 结构一致
        self.pool1 = nn.MaxPool2d(2)
        
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        
        self.features = {}

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

def evaluate():
    # --- 配置 ---
    BATCH_SIZE = 1000
    MODEL_PATH = "mnist_cnn_optimized.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"正在使用设备: {device}")

    # --- 1. 准备测试数据 ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 自动下载 MNIST 测试集
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 2. 加载模型 ---
    model = Net().to(device)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            print("✅ 模型权重加载成功")
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return
    else:
        print(f"❌ 找不到模型文件: {MODEL_PATH}")
        print("请先确保你已经运行过训练代码并保存了 .pth 文件")
        return

    model.eval()

    # --- 3. 执行推理 ---
    all_preds = []
    all_targets = []

    print("正在评估测试集 (10,000 张图片)...")
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    all_preds = np.array(all_preds).flatten()
    all_targets = np.array(all_targets).flatten()

    # --- 4. 计算指标 ---
    acc = accuracy_score(all_targets, all_preds)
    report = classification_report(all_targets, all_preds, digits=4)
    conf_matrix = confusion_matrix(all_targets, all_preds)

    print("\n" + "="*30)
    print(f"总体准确率 (Accuracy): {acc:.4f}")
    print("="*30)
    print("\n分类详细报告:\n")
    print(report)

    # --- 5. 绘制混淆矩阵 ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[str(i) for i in range(10)],
                yticklabels=[str(i) for i in range(10)])
    plt.title('Confusion Matrix - MNIST Test Set')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    # 保存图片用于报告
    plt.savefig('confusion_matrix.png')
    print("✅ 混淆矩阵已保存为 'confusion_matrix.png'")
    plt.show()

if __name__ == "__main__":
    evaluate()