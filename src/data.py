"""Dataset index, leakage-safe splits and image cache."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib

import cv2
import numpy as np
import pandas as pd

from . import config as C

cv2.setNumThreads(1)   # images are processed in parallel by several processes


def read_rgb(path):
    """Read an image as RGB (np.fromfile also works with non-English paths)."""
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _describe(path):
    """Size, file hash and a 256-bit picture hash."""
    raw = open(path, "rb").read()
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    dhash = np.packbits((small[:, 1:] > small[:, :-1]).ravel()).tobytes().hex()
    return w, h, hashlib.md5(raw).hexdigest(), dhash


def build_index(workers=6):
    """One row per image. The result is cached in results/index.csv."""
    out = C.RESULTS_DIR / "index.csv"
    if out.exists():
        return pd.read_csv(out)
    rows = [(c, i, f"{c}/{p.name}") for i, c in enumerate(C.CLASSES) for p in sorted((C.DATA_DIR / c).glob("*.jpg"))]
    df = pd.DataFrame(rows, columns=["class", "label", "path"])
    with ProcessPoolExecutor(workers) as ex:
        info = list(ex.map(_describe, [str(C.DATA_DIR / p) for p in df.path], chunksize=40))
    df[["width", "height", "md5", "dhash"]] = pd.DataFrame(info)
    df["group"] = _find_groups(df)
    df.drop(columns=["md5", "dhash"]).to_csv(out, index=False)
    return pd.read_csv(out)


def _find_groups(df, max_bits=10):
    """Give the same group number to images that must not be separated.

    Two images are linked if they are frames of the same video (file names that
    end in _<frame number>), identical files, or almost identical pictures
    (at most `max_bits` of 256 hash bits differ).
    """
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    stem = df.path.str.split("/").str[1].str.replace(".jpg", "", regex=False)
    video = stem.where(~stem.str.contains("_"), stem.str.split("_").str[0])
    for key in (video, df.md5):
        for idx in df.groupby(key).groups.values():
            for j in idx[1:]:
                parent[root(j)] = root(idx[0])
    bits = np.unpackbits(np.array([list(bytes.fromhex(x)) for x in df.dhash], np.uint8), axis=1).astype(np.float32)
    dist = bits @ (1 - bits).T
    dist = dist + dist.T
    for i, j in zip(*np.where(np.triu(dist <= max_bits, 1))):
        parent[root(j)] = root(i)
    return [root(i) for i in range(len(df))]


def make_splits(df):
    """70 % train, 15 % validation, 15 % test + 5 folds on train+validation.

    Every split is stratified (equal classes) and keeps each group together.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    if C.SPLIT_FILE.exists():
        return pd.read_csv(C.SPLIT_FILE)
    y, g = df.label.values, df.group.values
    part = np.zeros(len(df), int)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=C.SEED).split(y, y, g)):
        part[idx] = k
    split = np.where(part < 3, "test", np.where(part < 6, "val", "train"))
    fold = np.full(len(df), -1)
    rest = np.where(split != "test")[0]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED)
    for k, (_, idx) in enumerate(cv.split(y[rest], y[rest], g[rest])):
        fold[rest[idx]] = k
    out = pd.DataFrame({"path": df.path, "label": y, "group": g, "split": split, "fold": fold})
    assert out.groupby("group").split.nunique().max() == 1, "a group was divided between splits"
    out.to_csv(C.SPLIT_FILE, index=False)
    return out


def resize_image(rgb, size):
    """The only preprocessing step: resize to a square."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def _load_one(path, size):
    return resize_image(read_rgb(path), size)


def image_cache(df, size=C.IMG_SIZE, workers=6):
    """All images as one uint8 array (N, size, size, 3), stored on disk."""
    path = C.CACHE_DIR / f"images_{size}.npy"
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(df), size, size, 3))
        files = [str(C.DATA_DIR / p) for p in df.path]
        with ProcessPoolExecutor(workers) as ex:
            for i, im in enumerate(ex.map(partial(_load_one, size=size), files, chunksize=40)):
                arr[i] = im
        arr.flush()
        del arr
        tmp.replace(path)
    return np.load(path, mmap_mode="r")


if __name__ == "__main__":
    import time

    t = time.time()
    index = build_index()
    print(f"index ready: {len(index)} images, {time.time() - t:.0f}s")
    splits = make_splits(index)
    print(pd.crosstab(index["class"], splits.split))
    print("groups with more than one image:", (index.group.value_counts() > 1).sum())
    image_cache(index)
    print(f"image cache ready, {time.time() - t:.0f}s")
