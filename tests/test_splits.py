from pathlib import Path
import pandas as pd

S = Path(__file__).resolve().parents[1] / "data" / "splits"


def test_no_cluster_or_file_overlap_and_ratios():
    tr, va, te = (pd.read_csv(S / f"{n}.csv") for n in ("train_natural", "val", "test"))
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(a.cluster) & set(b.cluster)
        assert not set(a.md5) & set(b.md5)
    base = (tr["class"] == "Cracked").mean()
    for d in (va, te):
        assert abs((d["class"] == "Cracked").mean() - base) < 0.02
    u = pd.read_csv(S / "train_under_1to1.csv")
    assert u["class"].value_counts().nunique() == 1
