"""Per-epoch CNN, then a bidirectional GRU that reads the whole night in order."""
import torch
from torch import nn


class SleepStager(nn.Module):
    def __init__(self, width: int = 32, hidden: int = 128, drop: float = 0.3):
        super().__init__()

        def block(i, o, pool=None):
            layers = [nn.Conv2d(i, o, 3, stride=1 if pool else 2, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU()]
            return nn.Sequential(*layers, *([nn.MaxPool2d(pool)] if pool else []))

        # input 29 seconds x 60 frequencies
        self.cnn = nn.Sequential(block(1, width), block(width, 2 * width, (2, 2)), block(2 * width, 2 * width, (2, 3)))
        self.embed = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * width * 3 * 5, hidden), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, 5))

    def forward(self, x):  # (batch, epochs, 29, 60) -> (batch, epochs, 5)
        b, n = x.shape[:2]
        z = self.cnn(x.reshape(b * n, 1, 29, 60)).flatten(1)
        return self.head(self.gru(self.embed(z).reshape(b, n, -1))[0])
