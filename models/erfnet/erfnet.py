"""ERFNet — lightweight encoder-decoder for lane segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DownsamplerBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch - in_ch, 3, stride=2, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2, stride=2)
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-3)

    def forward(self, x):
        return F.relu(self.bn(torch.cat([self.conv(x), self.pool(x)], dim=1)))


class NonBottleneck1D(nn.Module):
    def __init__(self, ch, dropout, dilated=1):
        super().__init__()
        self.conv3x1 = nn.Conv2d(ch, ch, (3, 1), padding=(1, 0), bias=False)
        self.conv1x3 = nn.Conv2d(ch, ch, (1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(ch, eps=1e-3)
        self.conv3x1d = nn.Conv2d(ch, ch, (3, 1), padding=(dilated, 0), dilation=(dilated, 1), bias=False)
        self.conv1x3d = nn.Conv2d(ch, ch, (1, 3), padding=(0, dilated), dilation=(1, dilated), bias=False)
        self.bn2 = nn.BatchNorm2d(ch, eps=1e-3)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1x3(F.relu(self.conv3x1(x)))))
        out = self.bn2(self.conv1x3d(F.relu(self.conv3x1d(out))))
        return F.relu(self.drop(out) + x)


class UpsamplerBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1, output_padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-3)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ERFNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.encoder = nn.Sequential(
            DownsamplerBlock(3, 16),
            DownsamplerBlock(16, 64),
            *[NonBottleneck1D(64, 0.03) for _ in range(5)],
            DownsamplerBlock(64, 128),
            NonBottleneck1D(128, 0.3, dilated=2),
            NonBottleneck1D(128, 0.3, dilated=4),
            NonBottleneck1D(128, 0.3, dilated=8),
            NonBottleneck1D(128, 0.3, dilated=16),
            NonBottleneck1D(128, 0.3, dilated=2),
            NonBottleneck1D(128, 0.3, dilated=4),
            NonBottleneck1D(128, 0.3, dilated=8),
            NonBottleneck1D(128, 0.3, dilated=16),
        )
        self.decoder = nn.Sequential(
            UpsamplerBlock(128, 64),
            NonBottleneck1D(64, 0),
            NonBottleneck1D(64, 0),
            UpsamplerBlock(64, 16),
            NonBottleneck1D(16, 0),
            NonBottleneck1D(16, 0),
            nn.ConvTranspose2d(16, num_classes, 2, stride=2, bias=True),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))
