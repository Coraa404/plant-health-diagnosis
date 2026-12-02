from collections import Counter
import pytest

from plantai import (
    checkNoOverlap,
    labelFractionSubset,
    loadSplits,
    makeSplits,
    scanImageFolder,
)

def testScanFindsAllImages(fakeDataset):
    items = scanImageFolder(fakeDataset)
    assert len(items) == 20 + 16 + 12 + 2
    assert {c for _, c in items} == {"healthy", "blight", "rust"}

def testNoLeakage(fakeDataset, tmpPath):
    splits = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)
    # raises if path is in two splits
    checkNoOverlap(splits)
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    # nothing lost + nothing duplicated, so...
    assert total == 50


def testExactDuplicates(fakeDataset, tmpPath):
    splits = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)
    where = {}
    for name in ("train", "val", "test"):
        for path, _ in splits[name]:
            where[path] = name

    group = [where["blight/blight_000.png"], where["blight/dup_0.png"], where["blight/dup_1.png"]]
    assert len(set(group)) == 1


def testEveryClass(fakeDataset, tmpPath):
    splits = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)
    for name in ("train", "val", "test"):
        assert {c for _, c in splits[name]} == {"healthy", "blight", "rust"}


def testSplitsReused(fakeDataset, tmpPath):
    a = makeSplits(fakeDataset, tmpPath / "a.json", seed = 7)
    b = makeSplits(fakeDataset, tmpPath / "b.json", seed = 7)
    assert a["train"] == b["train"] and a["test"] == b["test"]

    # Second call with same output path loads existing file evn with new seed
    again = makeSplits(fakeDataset, tmpPath / "a.json", seed = 999)
    assert again["train"] == a["train"]
    assert loadSplits(tmpPath / "a.json")["train"] == a["train"]


def testDifferentSeed(fakeDataset, tmpPath):
    a = makeSplits(fakeDataset, tmpPath / "a.json", seed = 1)
    b = makeSplits(fakeDataset, tmpPath / "b.json", seed = 2)
    assert a["test"] != b["test"]


def testLabelSubset(fakeDataset, tmpPath):
    splits = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)
    train = splits["train"]
    trainPaths = {p for p, _ in train}

    small = labelFractionSubset(train, 0.25, seed = 0)
    large = labelFractionSubset(train, 0.5, seed = 0)
    full = labelFractionSubset(train, 1.0, seed = 0)

    assert {p for p, _ in small} <= {p for p, _ in large} <= trainPaths
    assert len(full) == len(train)
    assert len(small) < len(large) < len(full)

    # Every class represented
    tiny = labelFractionSubset(train, 0.01, seed = 0)
    assert Counter(c for _, c in tiny).keys() == {"healthy", "blight", "rust"}


def testLabelSubsetSeedChanges(fakeDataset, tmpPath):
    train = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)["train"]
    assert labelFractionSubset(train, 0.3, seed = 0) != labelFractionSubset(train, 0.3, seed = 1)


def testInvalidFraction(fakeDataset, tmpPath):
    train = makeSplits(fakeDataset, tmpPath / "s.json", seed = 1)["train"]
    with pytest.raises(ValueError):
        labelFractionSubset(train, 0.0)
    with pytest.raises(ValueError):
        labelFractionSubset(train, 1.5)



def testOverlapCatchesLeak():
    bad = {"train": [["a.png", "x"]], "val": [["a.png", "x"]], "test": []}
    with pytest.raises(AssertionError):
        checkNoOverlap(bad)