from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.body(x))

class ChessDepthwise(nn.Module):
    """Nine trainable weights per channel, scattered into a fixed 5x5 KRB mask."""
    def __init__(self, channels):
        super().__init__()
        import torch
        if channels % 3:
            raise ValueError("KRB requires channels divisible by three")
        offsets = [[(r,c) for r in range(5) for c in range(5) if (r==2 and c==2) or abs(r-2)*abs(c-2)==2],
                   [(r,c) for r in range(5) for c in range(5) if r==2 or c==2],
                   [(r,c) for r in range(5) for c in range(5) if abs(r-2)==abs(c-2)]]
        self.register_buffer("indices", torch.tensor([[r*5+c for r,c in offsets[i//(channels//3)]] for i in range(channels)]))
        self.weight = nn.Parameter(torch.empty(channels, 9))
        nn.init.uniform_(self.weight, -1/3, 1/3)
        self.channels = channels

    def forward(self, x):
        import torch.nn.functional as F
        w = self.weight.new_zeros(self.channels,25).scatter(1,self.indices,self.weight)
        return F.conv2d(x,w.reshape(self.channels,1,5,5),padding=2,groups=self.channels)


class MobileBlock(nn.Module):
    def __init__(self, channels, kernel="standard", expansion=6):
        super().__init__()
        hidden = channels*expansion
        dw = ChessDepthwise(hidden) if kernel=="krb" else nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden,bias=False)
        self.body = nn.Sequential(nn.Conv2d(channels,hidden,1,bias=False),nn.BatchNorm2d(hidden),nn.ReLU(),
                                  dw,nn.BatchNorm2d(hidden),nn.ReLU(),
                                  nn.Conv2d(hidden,channels,1,bias=False),nn.BatchNorm2d(channels))
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(channels,max(1,channels//4),1),nn.ReLU(),
                                nn.Conv2d(max(1,channels//4),channels,1),nn.Sigmoid())
        self.relu = nn.ReLU()

    def forward(self,x):
        y = self.body(x)
        return self.relu(x+y*self.se(y))
