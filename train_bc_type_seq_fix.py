# train_bc_type_seq_fix.py — Entraînement BC séquentiel «mémoire-sûr»
# - Supporte shards .npz OU paires .npy (_X.npy/_y.npy) avec mmap
# - Dataset indexé globalement, streaming par shard, cache LRU contrôlable
# - Val set pris comme le dernier `val_size` éléments pour éviter d’allouer un gros index
# - pin_memory activé uniquement si CUDA dispo
# - Option --use_fp16_cache pour réduire l’empreinte en RAM quand on lit des .npz
#
# Usage typique (CPU):
#   python train_bc_type_seq_fix.py --data_dir bc_seq_shards --epochs 5 --batch_size 4096 --num_workers 0 --cache_size 1 --out bc_policy_seq.pt
#
# Conversion recommandée (une seule fois) pour activer le mmap:
#   voir le script de conversion fourni à part (convert_seq_npz_to_npy.py)
import argparse, os, glob, random, math
from bisect import bisect_right
from collections import OrderedDict
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CLASSES = ['DeckPile', 'DeckStack', 'Reveal', 'PileStack', 'StackPile']
N_CLASSES = len(CLASSES)

# ------------------------- Dataset streaming par index global -------------------------
class SeqShardDataset(Dataset):
    """
    Dataset qui voit tous les shards seq_*.npz comme un seul gros jeu de données.
    S'il existe des paires *_X.npy/_y.npy, elles sont ouvertes en mmap (zéro copie RAM).
    Sinon, on lit le .npz (décompressé en RAM), avec un cache LRU limité en nombre de shards.

    Découpage train/val:
      - On réserve la "queue" globale pour la validation (val_size derniers exemples),
        le reste est train. Ça évite de constituer une énorme liste d'indices.
    """
    def __init__(
        self,
        data_dir: str,
        split: str,                 # "train" | "val"
        val_size: int = 200_000,
        cache_size: int = 1,
        use_fp16_cache: bool = False,
    ):
        assert split in ("train", "val")
        self.data_dir     = data_dir
        self.cache_size   = max(1, int(cache_size))
        self.use_fp16     = bool(use_fp16_cache)

        # Collecte des shards .npz
        shards = sorted(glob.glob(os.path.join(data_dir, "seq_*.npz")))
        if not shards:
            raise FileNotFoundError(f"Aucun shard 'seq_*.npz' trouvé dans {data_dir}")
        self.shards: List[str] = shards

        # État "npy présent ?"
        self._x_paths, self._y_paths, self._has_npy = [], [], []
        for p in self.shards:
            b = p[:-4]
            px, py = b + "_X.npy", b + "_y.npy"
            self._x_paths.append(px)
            self._y_paths.append(py)
            self._has_npy.append(os.path.exists(px) and os.path.exists(py))

        # Longueurs par shard & cumulées
        self.lens: List[int] = []
        self.cums: List[int] = []
        tot = 0
        for i, p in enumerate(self.shards):
            if self._has_npy[i]:
                Xmm = np.load(self._x_paths[i], mmap_mode="r")
                n = int(Xmm.shape[0])
                if i == 0:
                    self.in_dim = int(Xmm.shape[1])
            else:
                with np.load(p) as z:
                    X = z['X']
                    n = int(X.shape[0])
                    if i == 0:
                        self.in_dim = int(X.shape[1])
            self.lens.append(n)
            tot += n
            self.cums.append(tot)
        self.total = tot

        # Bornes train/val (sans allouer une énorme liste d'indices)
        self.val_size = min(int(val_size), self.total)
        self.train_size = self.total - self.val_size
        if split == "train":
            self.start, self.stop = 0, self.train_size
        else:
            self.start, self.stop = self.train_size, self.total

        # Cache LRU pour les shards .npz (ou pour garder les memmap ouverts)
        self._cache: "OrderedDict[str, Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        # Pré-calcul des offsets par shard pour split train/val
        # On va clipper chaque shard au segment [self.start, self.stop)
        self._shard_ranges: List[Tuple[int, int]] = []
        prev = 0
        for c in self.cums:
            self._shard_ranges.append((prev, c))  # [prev, c)
            prev = c

    def __len__(self):
        return self.stop - self.start

    # --- Outils d'accès shard/row par index global g ---
    def _locate(self, gidx: int) -> Tuple[int, int]:
        """Retourne (i, row) tel que gidx tombe dans le shard i, à la ligne `row`."""
        i = bisect_right(self.cums, gidx)
        shard_start = self.cums[i-1] if i > 0 else 0
        return i, gidx - shard_start

    def _get_shard_arrays(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Charge (ou mappe) X,y du shard i. LRU: on garde au plus cache_size shards.
        - Si paires .npy existent → np.load(..., mmap_mode='r') (zéro copie RAM)
        - Sinon .npz → lecture en RAM; si --use_fp16_cache, X est stocké en float16
        """
        path = self.shards[i]
        if path in self._cache:
            X, y = self._cache.pop(path)
            self._cache[path] = (X, y)
            return X, y

        if self._has_npy[i]:
            X = np.load(self._x_paths[i], mmap_mode="r")
            y = np.load(self._y_paths[i], mmap_mode="r")
        else:
            z = np.load(path)
            # NOTE: `z['X']` charge tout en RAM; réduire l'empreinte si demandé
            if self.use_fp16:
                X = z['X'].astype(np.float16, copy=False)
            else:
                X = z['X'].astype(np.float32, copy=False)
            y = z['y'].astype(np.int64, copy=False)
            z.close()

        self._cache[path] = (X, y)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return X, y

    def _global_to_local_row(self, g: int) -> Tuple[int, int]:
        """Convertit un index relatif au split (0..len-1) en (shard_idx, row_in_shard)."""
        gidx = g + self.start  # rebasculer dans les index globaux du dataset complet
        return self._locate(gidx)

    def __getitem__(self, idx: int):
        i, row = self._global_to_local_row(idx)
        X, y = self._get_shard_arrays(i)
        x = X[row]  # (in_dim,)
        tgt = int(y[row])
        # Si X est en fp16 (cache .npz), on caste au dernier moment en fp32 pour le modèle
        if x.dtype == np.float16:
            x = x.astype(np.float32, copy=False)
        return torch.from_numpy(x), torch.tensor(tgt, dtype=torch.long)

# ------------------------- Petit MLP pour classification -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, width: int = 256, depth: int = 3, pdrop: float = 0.1):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, width), nn.ReLU(inplace=True), nn.Dropout(pdrop)]
            d = width
        layers += [nn.Linear(d, n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ------------------------- Utilitaires -------------------------
def compute_class_counts(data_dir: str, has_npy: List[bool], shards: List[str], y_paths: List[str]) -> np.ndarray:
    """Calcule la distribution des classes en parcourant seulement y de chaque shard."""
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    for i, p in enumerate(shards):
        if has_npy[i]:
            y = np.load(y_paths[i], mmap_mode="r")
            binc = np.bincount(np.asarray(y, dtype=np.int64), minlength=N_CLASSES)
        else:
            with np.load(p) as z:
                y = z['y']
                binc = np.bincount(np.asarray(y, dtype=np.int64), minlength=N_CLASSES)
        counts += binc
    return counts

def make_dataloaders(args):
    # Datasets
    train_ds = SeqShardDataset(
        data_dir=args.data_dir, split="train",
        val_size=args.val_size, cache_size=args.cache_size,
        use_fp16_cache=args.use_fp16_cache,
    )
    val_ds = SeqShardDataset(
        data_dir=args.data_dir, split="val",
        val_size=args.val_size, cache_size=args.cache_size,
        use_fp16_cache=args.use_fp16_cache,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = (device.type == "cuda")

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,          # garder simple pour la val
        pin_memory=pin,
        drop_last=False,
    )
    return train_ds, val_ds, train_loader, val_loader

def build_model(in_dim: int, n_classes: int, args) -> nn.Module:
    model = MLP(in_dim, n_classes, width=args.width, depth=args.depth, pdrop=args.dropout)
    return model

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ------------------------- Entraînement -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Dossier contenant seq_*.npz (+/_X.npy/_y.npy)")
    ap.add_argument("--out", required=True, help="Chemin du modèle .pt à sauvegarder")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--val_size", type=int, default=200_000)
    ap.add_argument("--cache_size", type=int, default=1, help="LRU cache (#shards) si .npz; utile aussi pour garder des memmap ouverts")
    ap.add_argument("--use_fp16_cache", action="store_true", help="Si lecture .npz: garder X en float16 dans le cache RAM (divise ~par 2)")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)

    # Datasets + loaders
    train_ds, val_ds, train_loader, val_loader = make_dataloaders(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device} pin_memory={'yes' if device.type=='cuda' else 'no'}")
    print(f"[INFO] in_dim={train_ds.in_dim} n_classes={N_CLASSES} classes={CLASSES}")
    print(f"[INFO] dataset size train={len(train_ds)} val={len(val_ds)}")

    # Distribution des classes (sur tout le dataset)
    counts = compute_class_counts(
        args.data_dir, train_ds._has_npy, train_ds.shards, train_ds._y_paths
    )
    count_dict = {i: int(counts[i]) for i in range(N_CLASSES)}
    print(f"[INFO] class counts: {count_dict}")

    # Poids de classes type 'balanced': total/(C * count)
    total = counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        class_weights = (total / (N_CLASSES * np.maximum(counts, 1))).astype(np.float32)
    # normalisation optionnelle pour des magnitudes plus plaisantes
    class_weights = class_weights * (N_CLASSES / class_weights.sum())
    print(f"[INFO] class_weights: {class_weights.tolist()}")

    # Modèle + critère/optims
    model = build_model(train_ds.in_dim, N_CLASSES, args).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Boucle d'entraînement
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, n_batches = 0.0, 0

        for X, y in train_loader:
            X = X.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            # nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += loss.item()
            n_batches += 1

        tr_loss /= max(1, n_batches)

        # Validation rapide
        model.eval()
        correct, tot, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device, non_blocking=True).float()
                y = y.to(device, non_blocking=True)
                logits = model(X)
                loss = criterion(logits, y)
                val_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                tot += y.numel()
        val_loss /= max(1, len(val_loader))
        val_acc = 100.0 * correct / max(1, tot)
        print(f"[Ep {ep}] train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%")

    # Sauvegarde
    torch.save(
        {"state_dict": model.state_dict(), "in_dim": int(train_ds.in_dim), "classes": CLASSES},
        args.out,
    )
    print(f"Saved → {args.out}")

if __name__ == "__main__":
    main()
