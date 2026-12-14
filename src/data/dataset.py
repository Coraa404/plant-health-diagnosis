from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# average colour and spread of photos, wioll be replaced by numbers worked out from training images
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class PlantDataset(Dataset):

    def __init__(self, root: str | Path, items: Sequence[Sequence[str]], classes: Sequence[str], transform: Optional[Callable] = None):
        # finds the folder the image lives in
        self.root = Path(root)
        self.items = [(p, c) for p, c in items]
        #assigns numbers to the names
        self.classToIdx: Dict[str, int] = {c: i for i, c in  enumerate(classes)}
        # image edits to apply
        self.transform = transform


    def __len__(self):
        return len(self.items)


    def __getitem__(self, index: int):
        relPath, cls = self.items[index]
        with Image.open(self.root / relPath) as img:
            # makes sure it always has 3 colour channels
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.classToIdx[cls]


    def targets(self):
        return [self.classToIdx[c] for _, c in self.items]


def buildTransforms(imageSize: int = 128, train: bool = True, mean: Sequence[float] = DEFAULT_MEAN, std: Sequence[float] = DEFAULT_STD):
    normalise = transforms.normalize(mean = list(mean), std = list(std))
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(imageSize, scale = (0.5, 1.0), ratio = (0.8, 1.25)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColourJitter(brightness = 0.2, contrast = 0.2, saturation = 0.1, hue = 0.02),
                transforms.ToTensor(), # turns the picture to a grid of numbers
                normalise
            ]
        )

    return transforms.Compose([T.Resize((imageSize, imageSize)), transforms.ToTensor(), normalise])


def makeLoader(dataset: Dataset, batchSize: int = 32, train: bool = True, numWorkers: int = 2, seed: int = 0):
    generator = torch.Generator()
    # allows shuffling to be repeatable
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size = batchSize, shuffle = train, num_workers = numWorkers, drop_last = False, generator = generator if train else None, pin_memory = torch.cuda.is_available())


def computeMeanStd(dataset: PlantDataset, imageSize: int = 64):
    # ONLY FOR TRAINING DATASET
    plain = PlantDataset(dataset.root, dataset.items, list(dataset.classToIdx), transforms.Compose([transforms.Resize((imageSize, imageSize)), transforms.ToTensor()]))

    count = 0
    total = torch.zeros(3)
    totalSquares = torch.zeros(3)
    for img, _ in plain:
        pixels = img.view(3, -1)
        total += pixels.sum(dim = 1)
        totalSquares += (pixels ** 2).sum(dim = 1)
        count += pixels.shape[1]

    mean = total / count
    std = (totalSquares / count - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()