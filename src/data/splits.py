""" 
Images are grouped before splitting
Image groups are in the file's hash, exact duplicates are kept together
Splits are written to JSON file, then never reused
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


Item = Tuple[str, str]

def scanImageFolder(root: str | Path) -> List[Item]:
    """Scan root and sort"""

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    items: List[Item] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((path.relative_to(root).as_posix(), class_dir.name))
    if not items:
        raise ValueError(f"No images found in {root}. Expected root/<class_name>/<image>.")
    return items


def fileHash(path: str | Path) -> str:
    """MD5 of file contents, used only to group exact duplicates"""

    h = hashlib.md5()
    with open(path, "rb") as f:
        #Reads files in 1mb chunks so large files never need to be fullt loaded
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    # Spot duplicate files, identical bytes mean identical hash
    return h.hexdigest()



def defaultGroupFn(root: Path) -> Callable[[str], str]:
    """Group by file hash, exact duplicate files always end up in the same split"""

    def group(relPath: str) -> str:
        return fileHash(root / relPath)

    return group


def makeSplits(root: str | Path, outPath: str | Path, seed: int = 42, valFrac: float = 0.15, testFrac: float = 0.15, groupFn: Optional[Callable[[str], str]] = None, overwrite: bool= False,) -> Dict:
    """Create or load a grouped split file
        Returns a dict with keys 'classes', 'train', 'val', 'test, and 'meta' """

    outPath = Path(outPath)

    # if split already exists, load it
    if outPath.exists() and not overwrite:
        return loadSplits(outPath)
    if not 0 < valFrac + testFrac < 1:
        raise ValueError("valFrac and testFrac must be between 0 and 1")

    root = Path(root)
    items = scanImageFolder(root)
    classes = sorted({c for _, c in items})
    groupFn = groupFn or defaultGroupFn(root)

    # Collect groups by class
    groupsByClass: Dict[str, Dict[str, List[Item]]] = defaultdict(lambda: defaultdict(list))

    for item in items:
        groupsByClass[item[1]][groupFn(item[0])].append(item)

    rng = random.Random(seed)
    split: Dict[str, List[Item]] = {"train": [], "val": [], "test": []}
    for cls in classes:
        groupIDs = sorted(groupsByClass[cls])
        rng.shuffle(groupIDs)
        nGroups = len(groupIDs)
        nTest = max(1, round(nGroups * testFrac)) if nGroups >= 3 else 0
        nVal = max(1, round(nGroups * valFrac)) if nGroups >= 3 else 0
        testIDs = groupIDs[:nTest]
        valIDs = groupIDs[nTest : nTest + nVal]
        trainIDs = groupIDs[nTest + nVal :]
        for ids, name in ((trainIDs, "train"), (valIDs, "val"), (testIDs, "test")):
            for gid in ids:
                split[name].extend(groupsByClass[cls][gid])

            for name in split:
                split[name].sort()

        result = {
            "classes": classes,
            "train": [list(i) for i in split["train"]],
            "val": [list(i) for i in split["val"]],
            "test": [list(i) for i in split["test"]],
            "meta": {"seed": seed, "valFrac": valFrac, "testFrac": testFrac, "root": str(root)},
        }

        outPath.parent.mkdir(parents = True, exist_ok = True)
        with open(outPath, "w") as f:
            json.dump(result, f, indent = 1)
        return result

def loadSplits(path: str | Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def labelFractionSubset(trainItems: Sequence[Sequence[str]], fraction: float, seed: int = 0, minPerClass: int = 1,) -> List[Item]:
    """Items of each class are put in a fixed random order, determined by seed.
        A subset of fraction 'f' takes the first ceil of them. a smaller fraction is always contained ina  larger one"""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1)")
    byClass: Dict[str, List[Item]] = defaultdict(list)
    for path, cls in trainItems:
        byClass[cls].append((path, cls))

    rng = random.Random(seed)
    subset: List[Item] = []
    for cls in sorted(byClass):
        ordered = sorted(byClass[cls])
        rng.shuffle(ordered)
        k = max(minPerClass, math.ceil(fraction * len(ordered) - 1e-9))
        subset.extend(ordered[: min(k, len(ordered))])

    subset.sort()
    return subset


def classCounts(items: Sequence[Sequence[str]]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for _, cls in items:
        counts[cls] += 1
    return dict(sorted(counts.items()))


def checkNoOverlap(splits: Dict) -> None:
    """Raiose if any image path appears in more than 1 split"""
    seen: Dict[str, str] = {}
    for name in ("train", "val", "test"):
        for path, _ in splits[name]:
            if path in seen:
                raise AssertionError(f"Leakage: {path} is in both {seen[path]} and {name}")
            seen[path] = name
