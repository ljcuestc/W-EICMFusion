import torch
import torch.nn as nn
from torch.nn import init

class ECAAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1) 
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.gap(x)                              # (B, C, 1, 1)
        y = y.squeeze(-1).permute(0, 2, 1)           # (B, 1, C)
        y = self.conv(y)                             # (B, 1, C)
        y = self.sigmoid(y)                          # (B, 1, C)
        y = y.permute(0, 2, 1).unsqueeze(-1)         # (B, C, 1, 1)
        return x * y.expand_as(x)                    # 注意力加权

class DenseBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(DenseBlock, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, 
                               kernel_size=kernel_size, 
                               stride=stride, 
                               padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # 第二个卷积层
        self.conv2 = nn.Conv2d(out_channels, out_channels, 
                               kernel_size=kernel_size, 
                               stride=stride, 
                               padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 第三个卷积层 (输入通道 = 前两层输出拼接)
        self.conv3 = nn.Conv2d(out_channels * 2, out_channels, 
                               kernel_size=kernel_size, 
                               stride=stride, 
                               padding=kernel_size // 2)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # 激活函数
        self.relu = nn.ReLU(inplace=True)

        # ===== 在这里实例化 ECAAttention =====
        self.eca = ECAAttention(kernel_size=3)

    def forward(self, x):
        # 第一层卷积
        out1 = self.relu(self.bn1(self.conv1(x)))
        # 第二层卷积
        out2 = self.relu(self.bn2(self.conv2(out1)))
        # 拼接前两层的输出
        temp = torch.cat([out1, out2], dim=1)
        # 第三层卷积
        out3 = self.relu(self.bn3(self.conv3(temp)))
        
        # ===== 对 out3 施加 ECA 注意力 =====
        out3 = self.eca(out3)
        
        return out3

class ModularNetwork(nn.Module):
    def __init__(self, in_channels, num_blocks, kernel_size, stride):
        super(ModularNetwork, self).__init__()
        blocks = []
        out_channels = 130  # 初始输出通道数
        # 堆叠多个 DenseBlock
        for _ in range(num_blocks):
            blocks.append(DenseBlock(in_channels, out_channels, kernel_size, stride))
            in_channels = out_channels  # 更新输入通道
        
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.blocks(x)
        return x

if __name__ == "__main__":
    # 测试网络结构
    model = ModularNetwork(in_channels=1, num_blocks=3, kernel_size=3, stride=1)
    sample_input = torch.randn(1, 1, 64, 64)  
    output = model(sample_input)
    print(output.shape)
