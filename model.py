
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.fc = nn.Linear(128 * 4 * 4, 128)

    def forward(self, x):

        x = self.features(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        x = F.normalize(x, p=2, dim=1)

        return x
