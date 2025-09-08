# train_bc_type_firstmove.py
# Entraîne un classifieur (MLP) sur les shards .npz produits par make_bc_firstmove.py
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

class NPZShard(Dataset):
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)
        self.y = d["y"].astype(np.int64)
        self.classes = list(d["classes"])
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

class MLP(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_classes)
        )
    def forward(self, x): return self.net(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="bc_firstmove_shards", type=str)
    ap.add_argument("--epochs", default=5, type=int)
    ap.add_argument("--batch_size", default=1024, type=int)
    ap.add_argument("--lr", default=1e-3, type=float)
    ap.add_argument("--val_frac", default=0.1, type=float)
    ap.add_argument("--out", default="bc_policy_firstmove.pt", type=str)
    args = ap.parse_args()

    paths = sorted(Path(args.data_dir).glob("firstmove_*.npz"))
    assert paths, f"Aucun shard dans {args.data_dir}"
    # charge le 1er pour récupérer classes & dimension
    d0 = np.load(paths[0], allow_pickle=True)
    classes = list(d0["classes"])
    in_dim = d0["X"].shape[1]

    # datasets
    shards = [NPZShard(p) for p in paths]
    full = ConcatDataset(shards)
    N = len(full)
    valN = int(N * args.val_frac)
    trainN = N - valN
    g = torch.Generator().manual_seed(0)
    train_ds, val_ds = torch.utils.data.random_split(full, [trainN, valN], generator=g)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(in_dim, len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate(dl):
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for X,y in dl:
                X = X.to(device); y = y.to(device)
                logits = model(X)
                pred = logits.argmax(dim=1)
                correct += (pred==y).sum().item()
                total += y.numel()
        return correct/total if total>0 else 0.0

    for ep in range(1, args.epochs+1):
        model.train()
        total_loss = total_count = 0
        for X,y in train_dl:
            X = X.to(device); y = y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()*y.size(0); total_count += y.size(0)
        acc = evaluate(val_dl)
        print(f"[Ep {ep}] loss={total_loss/total_count:.4f}  val_acc={acc*100:.2f}%")

    torch.save({"state_dict": model.state_dict(),
                "in_dim": in_dim,
                "classes": classes}, args.out)
    print(f"Saved → {args.out}")

if __name__ == "__main__":
    main()
