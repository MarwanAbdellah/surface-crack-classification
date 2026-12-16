"""Leakage audit for the raw crack images: exact (MD5) and near-duplicate (dHash) clusters.

Writes data/audit_hashes.csv (path, class, md5, dhash, cluster) and reports/audit.md.
Near-duplicates = dHash Hamming distance <= 4, found by bucketing the 64 bits into 8 chunks
(pigeonhole: distance <= 4 => at least 4 of 8 byte-chunks equal; bucket on every 4-chunk combo).
"""
import hashlib, itertools, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MAX_DIST = 4


def hash_one(p):
    b = Path(p).read_bytes()
    img = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return p, hashlib.md5(b).hexdigest(), int("".join("1" if x else "0" for x in bits), 2)


def clusters(hashes):
    """Union-find over images whose dHash differ in <= MAX_DIST bits."""
    n = len(hashes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in itertools.combinations(range(8), 4):  # distance<=4 => at least 4 of 8 byte-chunks equal
        buckets = defaultdict(list)
        for i, h in enumerate(hashes):
            key = tuple((h >> (8 * c)) & 0xFF for c in pair)
            buckets[key].append(i)
        for ids in buckets.values():
            if len(ids) < 2 or len(ids) > 2000:  # huge buckets = blank/uniform images, skip pairing
                continue
            for a, b in itertools.combinations(ids, 2):
                if bin(hashes[a] ^ hashes[b]).count("1") <= MAX_DIST:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
    return [find(i) for i in range(n)]


def main():
    files = sorted(str(p) for c in ("Cracked", "Non Cracked") for p in (RAW / c).glob("*.jpg"))
    with Pool(6) as pool:
        rows = pool.map(hash_one, files, chunksize=256)
    df = pd.DataFrame(rows, columns=["path", "md5", "dhash"])
    df["class"] = df["path"].map(lambda p: Path(p).parent.name)
    df["path"] = df["path"].map(lambda p: str(Path(p).relative_to(ROOT)))
    df["cluster"] = clusters(df["dhash"].tolist())
    df["dhash"] = df["dhash"].map(lambda x: f"{x:016x}")
    df.to_csv(ROOT / "data" / "audit_hashes.csv", index=False)

    sizes = df.groupby("cluster").size()
    exact = df.duplicated("md5", keep=False).sum()
    cross = df.groupby("cluster")["class"].nunique().gt(1).sum()
    out = [
        "# Crack data audit", "",
        f"- Images: {len(df)} ({(df['class']=='Cracked').sum()} Cracked / {(df['class']!='Cracked').sum()} Non Cracked)",
        f"- Images sharing an exact MD5 with another file: {exact}",
        f"- Near-duplicate clusters (dHash<= {MAX_DIST}) with >1 image: {(sizes>1).sum()} "
        f"covering {sizes[sizes>1].sum()} images ({100*sizes[sizes>1].sum()/len(df):.1f}%)",
        f"- Largest cluster: {sizes.max()} images; clusters mixing both classes: {cross}",
        f"- Distinct groups (what the split must keep together): {len(sizes)}", "",
    ]
    # simulate the legacy pipeline: x3 augmentation then random 80/10/10 split
    rng = np.random.default_rng(42)
    src = np.repeat(np.arange(len(df)), 4)  # original + 3 augmented copies per image
    split = rng.choice(3, size=len(src), p=[0.8, 0.1, 0.1])
    train_src = set(src[split == 0])
    test_src = src[split == 2]
    leak = np.mean([s in train_src for s in test_src])
    out.append(f"- Simulated legacy split (x3 aug + random 80/10/10): {100*leak:.1f}% of test images have a copy of the same source photo in train.")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "audit.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
