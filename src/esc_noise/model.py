"""Small 3-block CNN used for both experiments (Section 5)."""

import torch
import torch.nn as nn


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """Conv-BN-ReLU-MaxPool x3 -> global average pool -> dropout -> linear.

    Layer names (conv1, conv2, conv3, fc) match the notebook so its saved
    checkpoints load directly.
    """

    def __init__(self, num_classes=50, dropout=0.3):
        super().__init__()
        self.conv1 = _block(1, 32)
        self.conv2 = _block(32, 64)
        self.conv3 = _block(64, 128)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv3(self.conv2(self.conv1(x)))
        x = torch.flatten(self.global_pool(x), 1)
        return self.fc(self.dropout(x))


def load_checkpoint(path, device, num_classes=50, dropout=0.3):
    model = BaselineCNN(num_classes=num_classes, dropout=dropout).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model
