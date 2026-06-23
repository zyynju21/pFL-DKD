from PIL import Image
from os.path import join
import imageio
from torch import nn
from torch.nn.modules.linear import Linear
from torch.utils.data import Dataset
from torchvision import transforms, models
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F

# import torchvision.models as models


# model of FedGMKD
class ResNet18(nn.Module):
    def __init__(self, args, code_length=64, num_classes=10):
        super(ResNet18, self).__init__()
        self.code_length = code_length
        self.num_classes = num_classes
        self.feature_extractor = models.resnet18(num_classes=self.code_length)
        self.classifier = nn.Sequential(nn.Linear(self.code_length, self.num_classes))

    def forward(self, x):
        # print("x.shape", x.shape)
        ## 提取特征
        z = self.feature_extractor(x)
        ## 特征分类
        p = self.classifier(z)
        # print("z.shape", z.shape)
        # print("p.shape", p.shape)
        return z, p


# model of PFL-DKD
class ResNet18_shallow(nn.Module):
    def __init__(self, args, code_length=64, num_classes=10):
        super().__init__()
        self.code_length = code_length
        self.num_classes = num_classes
        # 替换ResNet的初始层为SimpleCNN的浅层结构
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)  # 第一个浅层卷积
        self.pool = nn.MaxPool2d(2, 2)  # 公共池化层
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)  # 第二个浅层卷积

        # 浅层块的全连接层（与SimpleCNN完全一致）
        self.s1_fc1 = nn.Linear(6 * 14 * 14, 32)  # 第一个浅层表示层
        self.s2_fc1 = nn.Linear(16 * 5 * 5, 32)  # 第二个浅层表示层

        # 残差网络主干（从layer1开始）
        self.resnet = models.resnet18(pretrained=False)
        self.resnet.conv1 = nn.Identity()  # 禁用原初始卷积
        self.resnet.maxpool = nn.Identity()  # 禁用原池化层
        self.resnet.fc = nn.Identity()  # 禁用原始全连接层

        # 调整ResNet输入通道（匹配第二个浅层块输出）
        self.channel_adapter = nn.Sequential(
            nn.Conv2d(16, 64, kernel_size=1),  # 16通道转64通道
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        # 自适应全局平均池化（关键修复）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 输出[B, C, 1, 1]

        # 分类头
        self.resnet.fc = nn.Linear(512, code_length)
        self.classifier = nn.Linear(code_length, num_classes)

    def forward(self, x):
        # 第一个浅层块
        x = self.pool(F.relu(self.conv1(x)))  # [B,6,14,14]
        # shallow_rep1 = self.s1_fc1(x.view(-1, 6 * 14 * 14))  # [B,32]

        # 第二个浅层块
        x = self.pool(F.relu(self.conv2(x)))  # [B,16,5,5]
        shallow_rep2 = self.s2_fc1(x.view(-1, 16 * 5 * 5))  # [B,32]
        # print("shallow_rep2: ", shallow_rep2.shape)

        # 通道适配后输入ResNet
        x = self.channel_adapter(x)  # [B,64,5,5]

        # 修正特征提取流程
        x = self.resnet.layer1(x)  # [B,64,5,5] → layer1不改变尺寸
        x = self.resnet.layer2(x)  # [B,128,3,3]
        x = self.resnet.layer3(x)  # [B,256,2,2]
        x = self.resnet.layer4(x)  # [B,512,1,1]

        # 自适应池化 + 展平
        x = self.avgpool(x)  # [B,512,1,1]
        x = torch.flatten(x, 1)  # [B,512]

        # 最终输出
        z = self.resnet.fc(x)  # [B,code_length]
        p = self.classifier(z)  # [B,num_classes]

        return z, p, shallow_rep2
