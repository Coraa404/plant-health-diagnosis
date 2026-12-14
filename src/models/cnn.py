from typing import Sequence
import torch
from torch import nn

class residualBlock(nn.Module):

    def __init__(self, inChannels: int, outChannels: int, stride: int = 1):
        super().__init__()

        # splits the image into a 3x3 grid
        self.conv1 = nn.Conv2d(inChannels, outChannels, 3, stride, 1, bias = False)
        self.bn1 = nn.BatchNorm2d(outChannels)
        
        self.conv2 = nn.Conv2d(outChannels, outChannels, 3, 1, 1, bias = False)
        self.bn2 = nn.BatchNorm2d(outChannels)

        # Sets negative numbers to 0
        self.relu = nn.ReLU(inplace = True)


        if stride != 1 or inChannels != outChannels:
            self.shortcut: nn.Module = nn.Sequential(nn.Conv2d(inChannels, outChannels, 1, stride, bias = False), nn.BatchNorm2d(outChannels))
        else:
            # changes nothing
            self.shortcut = nn.Identity()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        #skips
        return self.relu(out + self.shortcut(x))


class PlantNet(nn.Module):

    def __init__(numClasses: int, widths: Sequence[int] = (32, 64, 128, 256), blocksPerStage: Sequence[int] = (2, 2, 2, 2), dropout: float = 0.3, inChannels: int = 3):
        super().__init__()

        if len(widths) != len(blocksPerStage):
            raise ValueError("widths and blocksPerStage must have the same length")

        # first look at the image
        self.stem = nn.Sequential(nn.Conv2d(inChannels, widths[0], 3, 1, 1, bias = False), nn.BatchNorm2d(widths[0]),nn.ReLU(inplace = True))

        stages = []
        inCh = widths[0]
        for i, (width, nBlocks) in enumerate(zip(widths, blocksPerStage)):
            if i == 0:
                stride = 1
            else:
                stride = 2
            layers = [residualBlock(inCh, width, stride)]
            layers += [residualBlock(width, width, 1) for _ in range(nBlocks - 1)]
            stages.append(nn.Sequential(*layers))
            inCh = width

        self.stages = nn.Sequential(*stages)

        # average each chunk to a number
        self.pool = nn.AdaptiveAvgPool2d(1)
        # network randomly ignores some of said numbers, to stop memorising training photos
        self.dropout = nn.Dropout(dropout)
        # one score per disease
        self.classifier = nn.Linear(inCh, numClasses)
        self.embeddingDim = inCh

        self.initWeights()


    def initWeights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode = "fan_out", nonlinearity = "relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


    def features(self, x: torch.Tensor):
        # Netwirj summary of each image, to be reused for later
        x = self.stem(x)
        x = self.stages(x)
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: torch.Tensor):
        # Photo batch in and a score comes out
        return self.classifier(self.dropout(self.features(x)))


def countParameters(model: nn.Module):
    # counts... how many parameters it has.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)