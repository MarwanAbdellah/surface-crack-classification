"""Train/evaluate one model on the clean crack splits (no augmentation, original images only).

    uv run python run_crack.py --model cnn --policy under_1to1 [--max-epochs 40]

Models/hyper-parameters are the legacy ones (Models/*/best_hparams.json). Images are cached once per
size as uint8 .npy (contrast x2 applied, as in the old notebooks). Model selection uses val only.
Writes results/crack_<model>_<policy>.json (+ test probs) and logs to MLflow (sqlite).
"""
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)
from torchvision.models import resnet18, ResNet18_Weights

from utils.hparam_search import _make_optimizer, _make_scheduler

ROOT = Path(__file__).resolve().parent
SIZE = {"ffnn": 64, "rnn": 64, "cnn": 128, "resnet": 224}
HP_DIR = {"ffnn": "FFNN", "rnn": "RNN", "cnn": "CNN", "resnet": "transfer_learning"}
MAX_EP = {"ffnn": 60, "rnn": 40, "cnn": 40, "resnet": 15}
PATIENCE = {"ffnn": 10, "rnn": 8, "cnn": 8, "resnet": 4}


def _load(args):
    p, s = args
    im = Image.open(ROOT / p).convert("L").resize((s, s), Image.BILINEAR)
    return np.asarray(ImageEnhance.Contrast(im).enhance(2.0), dtype=np.uint8)


def cache(size):
    f = ROOT / "data" / f"cache_{size}.npy"
    if not f.exists():
        paths = pd.read_csv(ROOT / "data" / "audit_hashes.csv")["path"].tolist()
        with Pool(6) as pool:
            arr = np.stack(pool.map(_load, [(p, size) for p in paths], chunksize=256))
        np.save(f, arr)
    return np.load(f, mmap_mode="r")


class CNN(nn.Module):
    FILTERS = [32, 64, 128, 256]

    def __init__(self, dropout, num_layers):
        super().__init__()
        L, prev = [], 1
        for f in self.FILTERS[:num_layers]:
            L += [nn.Conv2d(prev, f, 3, padding=1), nn.BatchNorm2d(f), nn.ReLU(), nn.MaxPool2d(2, 2)]
            prev = f
        self.features = nn.Sequential(*L)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


class FFNN(nn.Module):
    UNITS = [1024, 512, 256, 128]

    def __init__(self, dropout, num_layers, size=64):
        super().__init__()
        L, prev = [], size * size
        for u in self.UNITS[:num_layers]:
            L += [nn.Linear(prev, u), nn.BatchNorm1d(u), nn.ReLU(), nn.Dropout(dropout)]
            prev = u
        self.network = nn.Sequential(*L, nn.Linear(prev, 2))

    def forward(self, x):
        return self.network(x.flatten(1))


class RNN(nn.Module):
    def __init__(self, hidden_size, num_layers, size=64):
        super().__init__()
        self.lstm = nn.LSTM(size, hidden_size, num_layers, batch_first=True)
        self.classifier = nn.Sequential(nn.BatchNorm1d(hidden_size), nn.Linear(hidden_size, 2))
        for p in self.parameters():
            p.register_hook(lambda g: torch.clamp(g, -1.0, 1.0))

    def forward(self, x):
        return self.classifier(self.lstm(x.squeeze(1))[0][:, -1, :])


class Resnet(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        b = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        c = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            c.weight.copy_(b.conv1.weight.mean(1, keepdim=True))
        b.conv1, b.fc = c, nn.Sequential(nn.Dropout(dropout), nn.Linear(b.fc.in_features, 2))
        self.backbone = b

    def forward(self, x):
        return self.backbone(x)


def build(name, hp):
    return {"cnn": lambda: CNN(hp["dropout"], hp["num_layers"]), "ffnn": lambda: FFNN(hp["dropout"], hp["num_layers"]),
            "rnn": lambda: RNN(hp["hidden_size"], hp["num_layers"]), "resnet": lambda: Resnet(hp["dropout"])}[name]()


def batches(arr, idx, y, bs, dev, shuffle, mean, std):
    order = np.random.permutation(len(idx)) if shuffle else np.arange(len(idx))
    for i in range(0, len(order), bs):
        j = idx[order[i:i + bs]]
        x = torch.from_numpy(np.stack([arr[k] for k in j])).to(dev).float().div_(255).unsqueeze(1)
        yield (x - mean) / std, torch.from_numpy(y[order[i:i + bs]]).to(dev)


@torch.no_grad()
def predict(model, arr, idx, y, bs, dev, norm):
    model.eval(); out = []
    for x, _ in batches(arr, idx, y, bs, dev, False, *norm):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(model(x).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SIZE))
    ap.add_argument("--policy", required=True, choices=["natural", "under_2to1", "under_1to1"])
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev, hp = "cuda", json.loads((ROOT / "Models" / HP_DIR[a.model] / "best_hparams.json").read_text())
    arr = cache(SIZE[a.model])
    order = {p: i for i, p in enumerate(pd.read_csv(ROOT / "data" / "audit_hashes.csv")["path"])}
    sp = {}
    for n, f in (("train", f"train_{a.policy}"), ("val", "val"), ("test", "test")):
        d = pd.read_csv(ROOT / "data" / "splits" / f"{f}.csv")
        sp[n] = (d["path"].map(order).to_numpy(), (d["class"] == "Cracked").to_numpy().astype(np.int64))  # 1 = Cracked
    norm = (0.449, 0.226) if a.model == "resnet" else (0.5, 0.5)
    ytr = sp["train"][1]
    w = torch.tensor([len(ytr) / (2 * (ytr == 0).sum()), len(ytr) / (2 * (ytr == 1).sum())], dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w if a.policy == "natural" else None)  # class-weights only when train is imbalanced
    model = build(a.model, hp).to(dev)
    opt = _make_optimizer(hp["optimizer"], model.parameters(), hp["lr"], hp["weight_decay"])
    ep_max = a.max_epochs or MAX_EP[a.model]
    sched = _make_scheduler(hp["scheduler"], opt, ep_max)
    scaler, bs = torch.amp.GradScaler(), hp["batch_size"]
    best, bad, ck = 1e9, 0, ROOT / "models" / f"crack_{a.model}_{a.policy}.pt"
    ck.parent.mkdir(exist_ok=True); t0 = time.time()
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"); mlflow.set_experiment("crack-clean")
    with mlflow.start_run(run_name=f"{a.model}_{a.policy}"):
        mlflow.log_params({**hp, "model": a.model, "policy": a.policy, "n_train": len(ytr)})
        for ep in range(ep_max):
            model.train()
            for x, y in batches(arr, *sp["train"][:1], sp["train"][1], bs, dev, True, *norm):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            pv = predict(model, arr, sp["val"][0], sp["val"][1], 256, dev, norm)
            vloss = float(nn.functional.cross_entropy(torch.log(torch.stack([torch.tensor(1 - pv), torch.tensor(pv)], 1).clamp_min(1e-7)), torch.from_numpy(sp["val"][1])))
            sched.step(vloss) if hp["scheduler"] == "plateau" else sched.step()
            vf1 = f1_score(sp["val"][1], pv >= 0.5, average="macro")
            mlflow.log_metrics({"val_loss": vloss, "val_macro_f1": vf1}, step=ep); print(f"ep{ep} val_loss={vloss:.4f} f1={vf1:.4f}", flush=True)
            if vloss < best:
                best, bad = vloss, 0; torch.save(model.state_dict(), ck)
            else:
                bad += 1
                if bad >= PATIENCE[a.model]:
                    break
        model.load_state_dict(torch.load(ck))
        pv = predict(model, arr, sp["val"][0], sp["val"][1], 256, dev, norm)
        pt = predict(model, arr, sp["test"][0], sp["test"][1], 256, dev, norm); yt = sp["test"][1]
        pred, rng, accs, f1s = (pt >= 0.5).astype(int), np.random.default_rng(0), [], []
        for _ in range(500):
            i = rng.integers(0, len(yt), len(yt)); accs.append((pred[i] == yt[i]).mean()); f1s.append(f1_score(yt[i], pred[i], average="macro"))
        rep = classification_report(yt, pred, target_names=["Non Cracked", "Cracked"], output_dict=True)
        res = dict(model=a.model, policy=a.policy, n_train=int(len(ytr)), epochs_run=ep + 1, minutes=round((time.time() - t0) / 60, 1),
                   val_macro_f1=float(f1_score(sp["val"][1], pv >= 0.5, average="macro")),
                   test_accuracy=float((pred == yt).mean()), test_accuracy_ci95=[float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
                   test_macro_f1=float(f1_score(yt, pred, average="macro")), test_macro_f1_ci95=[float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
                   test_auroc=float(roc_auc_score(yt, pt)), test_pr_auc=float(average_precision_score(yt, pt)), test_mcc=float(matthews_corrcoef(yt, pred)),
                   per_class=rep, confusion_matrix=confusion_matrix(yt, pred).tolist())
        mlflow.log_metrics({"test_acc": res["test_accuracy"], "test_macro_f1": res["test_macro_f1"]})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"crack_{a.model}_{a.policy}.json").write_text(json.dumps(res, indent=2))
    np.save(ROOT / "results" / f"crack_{a.model}_{a.policy}_test_probs.npy", pt)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_class",)}, indent=1))


if __name__ == "__main__":
    main()
