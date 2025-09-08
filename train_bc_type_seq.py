# train_bc_type_seq.py
# Entraîne un classifieur (type de coup) sur des shards .npz produits par lb_replay_seq_make.py
# Lecture streaming par shard (évite de charger tout le dataset).
import argparse, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

class MLP(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(256, n_cls),
        )
    def forward(self, x): return self.net(x)

def load_shard(path):
    z = np.load(path)
    X = z["X"].astype(np.float32)
    y = z["y"].astype(np.int64)
    classes = list(z["classes"])
    return X, y, classes

def make_loaders_from_numpy(X, y, val_frac=0.1, batch_size=8192, pin=False):
    n = len(y)
    idx = np.arange(n); np.random.shuffle(idx)
    n_val = int(n * val_frac)
    val_idx = idx[:n_val]; tr_idx = idx[n_val:]
    Xt = torch.from_numpy(X[tr_idx]); yt = torch.from_numpy(y[tr_idx])
    Xv = torch.from_numpy(X[val_idx]); yv = torch.from_numpy(y[val_idx])
    tr_loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True, pin_memory=pin)
    va_loader = DataLoader(TensorDataset(Xv, yv), batch_size=batch_size*2, shuffle=False, pin_memory=pin)
    return tr_loader, va_loader, len(tr_idx), len(val_idx)

def compute_class_weights(y, n_cls):
    # inverse fréquence
    counts = np.bincount(y, minlength=n_cls).astype(np.float64)
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    w = inv * (n_cls / inv.sum())
    return torch.tensor(w, dtype=torch.float32)

def train_one_epoch(model, loader, device, opt, crit, max_batches=None):
    model.train(); total_loss=0.0; nb=0
    for b,(x,y) in enumerate(loader,1):
        x=x.to(device); y=y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = crit(logits, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()*y.size(0); nb += y.size(0)
        if max_batches and b>=max_batches: break
    return total_loss/max(1,nb)

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval(); ok=0; tot=0
    for x,y in loader:
        x=x.to(device); y=y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        ok += (pred==y).sum().item(); tot += y.size(0)
    return 100.0*ok/max(1,tot)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="bc_seq_shards", type=str)
    ap.add_argument("--epochs", default=20, type=int)
    ap.add_argument("--batch_size", default=8192, type=int)
    ap.add_argument("--lr", default=1e-3, type=float)
    ap.add_argument("--val_frac", default=0.1, type=float)
    ap.add_argument("--out", default="bc_policy_seq.pt", type=str)
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_batches_per_shard", default=0, type=int, help="0=all")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    shards = sorted(Path(args.data_dir).glob("seq_*.npz"))
    if not shards:
        print("Aucun shard trouvé."); return

    # Inspect premier shard pour dimensions
    X0, y0, classes = load_shard(shards[0])
    in_dim = X0.shape[1]; n_cls = int(np.max(y0))+1
    print(f"[INFO] in_dim={in_dim} n_classes={n_cls} classes={classes}")

    model = MLP(in_dim, n_cls).to(device)
    # Perte avec class weights (recalculées par shard) + label smoothing
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for ep in range(1, args.epochs+1):
        random.shuffle(shards)
        ep_loss=0.0; ep_train_n=0
        # on évaluera sur le dernier shard de l'époque (rapide)
        val_acc = None
        t0=time.time()
        for s_idx, spath in enumerate(shards,1):
            X, y, _ = load_shard(spath)
            # pondération de classes sur CE shard
            cw = compute_class_weights(y, n_cls).to(device)
            crit.weight = cw
            tr_loader, va_loader, ntr, nva = make_loaders_from_numpy(
                X, y, val_frac=args.val_frac, batch_size=args.batch_size,
                pin=(device.type=="cuda")
            )
            loss = train_one_epoch(model, tr_loader, device, opt, crit,
                                   max_batches=args.max_batches_per_shard if args.max_batches_per_shard>0 else None)
            ep_loss += loss*ntr; ep_train_n += ntr
            # évalue vite sur ce shard (on garde la dernière mesure de l’époque)
            val_acc = eval_acc(model, va_loader, device)

        sched.step()
        dt=time.time()-t0
        print(f"[Ep {ep}] loss={ep_loss/max(1,ep_train_n):.4f}  val_acc={val_acc:.2f}%  (time {dt:.1f}s)")

    torch.save({"model":model.state_dict(), "in_dim":in_dim, "n_cls":n_cls, "classes":classes}, args.out)
    print(f"Saved → {args.out}")

if __name__=="__main__":
    main()
