import torch
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # useful stateless functions


def conv_block(in_ch, out_ch):
    """Conv -> BatchNorm -> ReLU. Keeps spatial size (padding=1)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    """Two conv blocks with a skip connection: out = x + F(x)."""
    def __init__(self, ch):
        super().__init__()
        self.f = nn.Sequential(conv_block(ch, ch), conv_block(ch, ch))

    def forward(self, x):
        return x + self.f(x)


class Net(nn.Module):
    """ResNet-9 style CNN."""
    def __init__(self, input_channels=3, num_classes=10, dropout=0.0):
        super(Net, self).__init__()

        self.features = nn.Sequential(
            # Prep: 3 x 32x32 -> 64 x 32x32
            conv_block(input_channels, 64),

            # Layer 1: -> 128 x 16x16 (+ residual)
            conv_block(64, 128),
            nn.MaxPool2d(2),
            ResBlock(128),

            # Layer 2: -> 256 x 8x8
            conv_block(128, 256),
            nn.MaxPool2d(2),

            # Layer 3: -> 512 x 4x4 (+ residual)
            conv_block(256, 512),
            nn.MaxPool2d(2),
            ResBlock(512),

            # Global average pooling: 512 x 4x4 -> 512 x 1x1
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x