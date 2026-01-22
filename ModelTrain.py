# 导入模块
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import torch.optim as optim
from EfficientNetB0 import *
from tqdm import tqdm
from PIL import Image
import torch.nn as nn
import torch
import os


# 自定义数据集类
class MFCCDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir  # 获取MFCC特征热力图的文件路径。
        self.file_paths = []  # 用于存储完整的文件路径。
        self.labels = []  # 用于存储标签。
        self.label_to_idx = {}  # 初始化表签到索引的映射。
        self._load_data()  # 调用方法加载数据集。
        self.transform = transforms.Compose([transforms.ToTensor()])  # 将PIL图像转换为Tensor。

    def _load_data(self):  # 加载数据集。
        for file_name in os.listdir(self.data_dir):  # 读取文件夹下所有MFCC特征图。
            file_path = os.path.join(self.data_dir, file_name)  # 获取文件的完整路径。
            label = file_name.split('_')[0]  # 提取标签（文件第一个下划线前的内容）。
            self.file_paths.append(file_path)  # 添加完整的文件路径。
            self.labels.append(label)  # 添加MFCC特征图相应的标签信息。
        unique_labels = sorted(list(set(self.labels)))  # 确保标签的唯一性
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}  # 创建标签到索引的映射（即label_to_idx字典）。

    def __len__(self):  # 获取训练数据集的总长度。
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]  # 按照位置索引读取文件路径。
        label = self.labels[idx]  # 按照位置索引读取文件对应的标签信息。
        image = Image.open(file_path).convert('RGB')  # 加载MFCC特征热力图。
        if self.transform:
            image = self.transform(image)  # 应用转换，将图像转换为Tensor。
        label_idx = self.label_to_idx[label]  # 获取标签对应在字典中的索引。
        return image, label_idx  # 返回MFCC特征热力图和字典中的索引。


# 定义训练流程
def train(data_dir, batch_size, num_epochs, learning_rate, model_save_path, pretrained_model_path=None):
    """
    :param data_dir: 设置数据集的路径。
    :param batch_size: 设置批处理大小。
    :param num_epochs: 设置迭代次数。
    :param learning_rate: 设置学习率。
    :param pretrained_model_path: 预训练模型的路径，如果为None则不加载预训练模型
    """
    # 加载数据集
    dataset = MFCCDataset(data_dir=data_dir)
    num_train = int(0.8 * len(dataset))
    num_val = len(dataset) - num_train
    train_dataset, val_dataset = random_split(dataset, [num_train, num_val])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    num_classes = len(dataset.label_to_idx)  # 获取类别数。
    model = efficientnet_b0(num_classes=num_classes)  # 初始化EfficientNet-B0模型。

    # 加载预训练模型
    if pretrained_model_path:
        model.load_state_dict(torch.load(pretrained_model_path))
        print(f"成功加载预训练模型: {pretrained_model_path}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 设置用于训练的设备为GPU。
    print(f"使用设备: {device}")
    model.to(device)  # 将模型移动至device上。
    criterion = nn.CrossEntropyLoss()  # 定义损失函数。
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # 定义优化器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3)  # 自适应学习率调整

    best_val_loss = float('inf')

    # 设定迭代次数
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()  # 训练模型。
        train_running_loss = 0.0  # 初始化训练损失值为0。
        for images, labels in tqdm(train_loader):  # 获取图像文件和标签信息，并查看进度。
            images, labels = images.to(device), labels.to(device)  # 将图像文件images和标签信息labels移动到device上。
            optimizer.zero_grad()  # 清除梯度，防止梯度累积。
            outputs = model(images)  # 将图像文件images传入到模型中。
            loss = criterion(outputs, labels)  # 计算模型输出outputs与真实标签labels之间的损失。
            loss.backward()  # 进行反向传播，计算损失相对于模型参数的梯度。
            optimizer.step()  # 根据计算得到的梯度，更新模型的参数。
            train_running_loss += loss.item()  # 将当前批次的损失值累加到running_loss中，用于跟踪训练过程中的总损失。
        train_loss = train_running_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(val_loader):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
        val_loss = val_running_loss / len(val_loader)

        # 调整学习率
        scheduler.step(val_loss)

        # 若验证损失值小于之前的验证损失值，则保存模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"模型已保存至: {model_save_path}, 验证损失: {val_loss:.4f}")

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")


if __name__ == "__main__":
    data_dir = r"D:\Kaggle\birdclef_2025\MFCC112"  # 存储MFCC特征热力图的文件夹路径。
    dataset = MFCCDataset(data_dir)
    Save_path = "EfficientnetB0_112.pt"  # 设置保存模型参数的路径。
    train(data_dir=data_dir, batch_size=32, num_epochs=1, learning_rate=0.001, model_save_path=Save_path)  # 设定训练的参数。
