"""LPRNet 风格车牌字符识别模型（CNN 主干 + BiLSTM + CTC）。

输入: 单通道灰度车牌图 (B, 1, 48, 160)
输出: 逐时间步 logits (B, T, num_classes)，配合 CTC 贪心解码得到字符序列。
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out, kernel=3, padding=1, pool=False):
        super().__init__()
        layers = [nn.Conv2d(ch_in, ch_out, kernel, padding=padding),
                  nn.BatchNorm2d(ch_out),
                  nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class LPRNet(nn.Module):
    """轻量 CNN + BiLSTM + CTC，参考 LPRNet 设计。"""

    def __init__(self, num_classes: int = 66, hidden: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(1, 64, pool=True),      # 48 -> 24
            ConvBlock(64, 128, pool=True),    # 24 -> 12
            ConvBlock(128, 256),              # 12 -> 12
            ConvBlock(256, 256),              # 12 -> 12
            ConvBlock(256, 512, padding=0),   # 12 -> 10
            ConvBlock(512, 512, padding=0),   # 10 -> 8
        )
        self.map_to_seq = nn.Conv2d(512, hidden, 1)
        self.bn = nn.BatchNorm2d(hidden)
        # 每时间步特征 = 一列 (H' x hidden)，压缩到 hidden 再进 RNN
        self.reduce = nn.Linear(8 * hidden, hidden)
        self.rnn = nn.LSTM(hidden, hidden // 2, num_layers=2,
                           bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.backbone(x)                 # (B, 512, 8, W')
        x = self.bn(self.map_to_seq(x))      # (B, hidden, 8, W')
        b, c, h, w = x.shape
        x = x.permute(0, 3, 2, 1).reshape(b, w, h * c)  # (B, W', 8*hidden)
        x = self.reduce(x)                   # (B, W', hidden)
        x, _ = self.rnn(x)                   # (B, W', hidden)
        x = self.fc(x)                       # (B, W', num_classes)
        return x


def greedy_decode(logits: torch.Tensor) -> list:
    """CTC 贪心解码: logits (B, T, C) -> 每个样本的类别 id 序列（去掉 blank 与连续重复）。"""
    preds = logits.argmax(dim=-1).cpu().numpy()  # (B, T)
    out = []
    for p in preds:
        seq = []
        prev = None
        for c in p:
            if c != 0 and c != prev:
                seq.append(int(c))
            prev = int(c)
        out.append(seq)
    return out


if __name__ == "__main__":
    m = LPRNet()
    x = torch.randn(2, 1, 48, 160)
    y = m(x)
    print("output:", tuple(y.shape))
    n = sum(p.numel() for p in m.parameters())
    print("params: %.2fM" % (n / 1e6))
