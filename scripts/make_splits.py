"""Clean crack splits: group-stratified 80/10/10 on ORIGINAL images (no augmentation).

Groups = exact/near-duplicate clusters from scripts/audit.py, so look-alike images never straddle
splits. val/test keep the natural class ratio. Only the TRAIN set gets an under-balance policy:
  natural    - all train images (use class-weighted loss)
  under_2to1 - majority class cut to 2x the minority
  under_1to1 - majority class cut to the minority count
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "splits"


def main():
    df = pd.read_csv(ROOT / "data" / "audit_hashes.csv")
    y = (df["class"] == "Cracked").astype(int)
    folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42).split(df, y, df["cluster"]))
    test_idx = folds[0][1]
    rest = df.drop(df.index[test_idx])
    ry = (rest["class"] == "Cracked").astype(int)
    f2 = list(StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=42).split(rest, ry, rest["cluster"]))
    tr, va = rest.iloc[f2[0][0]], rest.iloc[f2[0][1]]
    te = df.iloc[test_idx]
    OUT.mkdir(parents=True, exist_ok=True)
    va.to_csv(OUT / "val.csv", index=False)
    te.to_csv(OUT / "test.csv", index=False)
    tr.to_csv(OUT / "train_natural.csv", index=False)
    n_min = (tr["class"] == "Cracked").sum()
    for name, ratio in (("under_2to1", 2), ("under_1to1", 1)):
        maj = tr[tr["class"] != "Cracked"].sample(n=min(ratio * n_min, (tr["class"] != "Cracked").sum()), random_state=42)
        pd.concat([tr[tr["class"] == "Cracked"], maj]).sample(frac=1, random_state=42).to_csv(OUT / f"train_{name}.csv", index=False)
    rows = ["| split | Cracked | Non Cracked |", "|---|---|---|"]
    for n in ("train_natural", "train_under_2to1", "train_under_1to1", "val", "test"):
        d = pd.read_csv(OUT / f"{n}.csv")
        rows.append(f"| {n} | {(d['class']=='Cracked').sum()} | {(d['class']!='Cracked').sum()} |")
    (ROOT / "reports" / "split_counts.md").write_text("\n".join(rows), encoding="utf8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
