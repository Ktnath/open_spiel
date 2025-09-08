# eval_infer_bc.py
# - eval : métriques détaillées sur le split validation
#          + prise en charge de la règle "prefer_reveal" (none | always | near_top)
# - infer: prédiction sur un vecteur (36 floats) ou un CSV (N x 36)
#          + même règle "prefer_reveal"
#
# Exemples :
# 1) Évaluer SANS/d’AVEC la règle :
#    python eval_infer_bc.py eval --data_dir bc_seq_shards --model bc_policy_seq.pt --out_csv bc_eval.csv
#    python eval_infer_bc.py eval --data_dir bc_seq_shards --model bc_policy_seq.pt --out_csv bc_eval_pref.csv --prefer_reveal always
#
# 2) Inférer sur un vecteur + prioriser Reveal si légal :
#    python eval_infer_bc.py infer --model bc_policy_seq.pt --vector "0.1,...,1.0" --prefer_reveal always --legal "DeckPile,Reveal"
#
# 3) Inférer sur un CSV (N x 36) + règles par ligne via un CSV parallèle (listes) :
#    python eval_infer_bc.py infer --model bc_policy_seq.pt --csv samples36.csv --prefer_reveal near_top --near 0.05 --legal_csv legal_per_row.txt
import argparse, csv, sys, numpy as np, torch
from pathlib import Path

# Réutilise Dataset/MLP/CLASSES du script d'entraînement
from train_bc_type_seq_fix import SeqShardDataset, MLP, CLASSES

# ------------------ Règles "Reveal prioritaire" (inférence) ------------------
def _to_numpy1d(logits):
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    return np.asarray(logits, dtype=np.float32).reshape(-1)

def _probs_from_logits(logits):
    z = logits - np.max(logits)
    p = np.exp(z)
    return p / np.sum(p)

def _normalize_legal(legal_types):
    """Accepte None, string 'A,B', ou liste; renvoie liste de strings ou None."""
    if legal_types is None:
        return None
    if isinstance(legal_types, str):
        items = [s.strip() for s in legal_types.replace(";", ",").split(",") if s.strip()]
        return items if items else None
    return list(legal_types)

def pick_type_with_reveal_policy(logits, legal_types=None, mode="always", near=0.05):
    """
    logits: array-like de taille 5 (DeckPile, DeckStack, Reveal, PileStack, StackPile)
    legal_types: None (= tout autorisé) ou liste de strings autorisés.
    mode:
      - "always"   : si 'Reveal' est légal -> renvoie 'Reveal'
      - "near_top" : si 'Reveal' est légal ET que P(Reveal) est à near du meilleur -> 'Reveal'
      - "none"     : pas de règle, renvoie le top-1 du modèle
    near: marge autorisée (ex. 0.05 = 5%) pour "near_top"
    """
    logits = _to_numpy1d(logits)
    probs = _probs_from_logits(logits)
    legal_types = _normalize_legal(legal_types)
    if legal_types is None:
        legal_types = CLASSES

    best_idx = int(np.argmax(probs))
    best_cls = CLASSES[best_idx]

    if mode is None or mode == "none":
        return best_cls, probs

    try:
        r_idx = CLASSES.index("Reveal")
    except ValueError:
        r_idx = 2  # par défaut (conforme à CLASSES)

    reveal_legal = ("Reveal" in legal_types)

    if mode == "always":
        if reveal_legal:
            return "Reveal", probs
        return best_cls, probs

    if mode == "near_top":
        if reveal_legal:
            if probs[r_idx] >= probs[best_idx] - near:
                return "Reveal", probs
        return best_cls, probs

    return best_cls, probs

# ------------------ Métriques (évaluation) ------------------
def confusion_and_metrics(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    support = cm.sum(axis=1)
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n_classes), where=(cm.sum(axis=0)!=0))
    recall    = np.divide(tp, support,         out=np.zeros(n_classes), where=(support!=0))
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(n_classes), where=(precision+recall)!=0)

    acc = tp.sum() / max(1, cm.sum())
    macro_f1 = f1.mean() if n_classes else 0.0
    return cm, acc, precision, recall, f1, support, macro_f1

def topk_acc(logits_all, y_all, k=2):
    topk = np.argpartition(logits_all, -k, axis=1)[:, -k:]
    correct = sum(int(y in row) for y, row in zip(y_all, topk))
    return correct / max(1, len(y_all))

# ------------------ Légaux par ligne (fichier) ------------------
def parse_legal_row_str(row_str):
    """Ex: 'Reveal,PileStack'  -> ['Reveal','PileStack']"""
    if row_str is None:
        return None
    items = [s.strip() for s in row_str.replace(";", ",").split(",") if s.strip()]
    return items if items else None

def load_legal_per_row_from_csv(path):
    """
    Fichier texte simple : une ligne par sample, avec les types légaux séparés par virgule/point-virgule.
    Lignes vides => None => tout légal.
    """
    legal = []
    with open(path, "r", newline="") as f:
        for line in f:
            s = line.strip()
            legal.append(parse_legal_row_str(s) if s else None)
    return legal

# ------------------ Chargement modèle ------------------
def load_model(model_path: str, in_dim: int, classes):
    ckpt = torch.load(model_path, map_location="cpu")
    classes = ckpt.get("classes", classes)
    model = MLP(in_dim, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes

# ------------------ Commande: eval ------------------
def cmd_eval(args):
    # dataset val (mêmes réglages que train)
    val_ds = SeqShardDataset(
        data_dir=args.data_dir, split="val",
        val_size=args.val_size, cache_size=1, use_fp16_cache=False
    )
    loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model, classes = load_model(args.model, val_ds.in_dim, CLASSES)
    n_classes = len(classes)
    y_true = []
    y_pred_model = []
    y_pred_rule  = []
    logits_stack = []

    # Prépare la source des "légaux" pour eval
    legal_global = _normalize_legal(args.legal)
    legal_per_row = None
    if args.legal_csv:
        legal_per_row = load_legal_per_row_from_csv(args.legal_csv)

    with torch.no_grad():
        seen = 0
        for X, y in loader:
            X = X.float()
            logits = model(X).numpy()   # (B,5)

            # prédiction brute du modèle
            pred_model = np.argmax(logits, axis=1)

            # prédiction après règle (si activée)
            if args.prefer_reveal != "none":
                chosen = []
                for i in range(logits.shape[0]):
                    lt = legal_per_row[seen+i] if legal_per_row is not None else legal_global
                    cls, _ = pick_type_with_reveal_policy(
                        logits[i], lt, mode=args.prefer_reveal, near=args.near
                    )
                    chosen.append(CLASSES.index(cls))
                pred_rule = np.array(chosen, dtype=np.int64)
            else:
                pred_rule = pred_model

            y_true.append(y.numpy())
            y_pred_model.append(pred_model)
            y_pred_rule.append(pred_rule)
            logits_stack.append(logits)
            seen += logits.shape[0]

    y_true = np.concatenate(y_true)
    y_pred_model = np.concatenate(y_pred_model)
    y_pred_rule  = np.concatenate(y_pred_rule)
    logits_all = np.concatenate(logits_stack)

    # Métriques "modèle brut"
    cm_m, acc_m, prec_m, rec_m, f1_m, sup_m, macro_f1_m = confusion_and_metrics(y_true, y_pred_model, n_classes)
    top2 = topk_acc(logits_all, y_true, k=2)
    top3 = topk_acc(logits_all, y_true, k=3)

    # Métriques "après règle"
    cm_r, acc_r, prec_r, rec_r, f1_r, sup_r, macro_f1_r = confusion_and_metrics(y_true, y_pred_rule, n_classes)

    print("\n=== Raw model ===")
    print(f"Accuracy: {acc_m*100:.2f}% | Top-2: {top2*100:.2f}% | Top-3: {top3*100:.2f}% | Macro-F1: {macro_f1_m:.3f}")
    print("Per-class (raw): class\tprec\trecall\tF1\tsupport")
    for i, name in enumerate(classes):
        print(f"{name}\t{prec_m[i]:.3f}\t{rec_m[i]:.3f}\t{f1_m[i]:.3f}\t{sup_m[i]}")

    print("\n=== After rule (prefer_reveal:", args.prefer_reveal, ") ===")
    print(f"Accuracy: {acc_r*100:.2f}% | Macro-F1: {macro_f1_r:.3f}")
    print("Per-class (ruled): class\tprec\trecall\tF1\tsupport")
    for i, name in enumerate(classes):
        print(f"{name}\t{prec_r[i]:.3f}\t{rec_r[i]:.3f}\t{f1_r[i]:.3f}\t{sup_r[i]}")

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        # confusion matrices
        with open(out.with_name(out.stem+"_confusion_raw.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow([""]+list(classes))
            for i, row in enumerate(cm_m):
                w.writerow([classes[i]]+row.tolist())
        with open(out.with_name(out.stem+"_confusion_ruled.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow([""]+list(classes))
            for i, row in enumerate(cm_r):
                w.writerow([classes[i]]+row.tolist())
        # per-class tables
        with open(out.with_name(out.stem+"_perclass_raw.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class","precision","recall","f1","support"])
            for i, name in enumerate(classes):
                w.writerow([name, f"{prec_m[i]:.6f}", f"{rec_m[i]:.6f}", f"{f1_m[i]:.6f}", int(sup_m[i])])
        with open(out.with_name(out.stem+"_perclass_ruled.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class","precision","recall","f1","support"])
            for i, name in enumerate(classes):
                w.writerow([name, f"{prec_r[i]:.6f}", f"{rec_r[i]:.6f}", f"{f1_r[i]:.6f}", int(sup_r[i])])
        print(f"\nSaved CSVs next to {out}")

# ------------------ Commande: infer ------------------
def parse_vector(vec_str: str):
    parts = [p.strip() for p in vec_str.replace(";", ",").split(",") if p.strip()]
    arr = np.array([float(x) for x in parts], dtype=np.float32)
    if arr.shape[0] != 36:
        raise ValueError(f"Expected 36 floats, got {arr.shape[0]}")
    return arr

def cmd_infer(args):
    ckpt = torch.load(args.model, map_location="cpu")
    classes = ckpt.get("classes", CLASSES)
    in_dim = int(ckpt.get("in_dim", 36))
    model = MLP(in_dim, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    prefer_mode = args.prefer_reveal
    near = args.near
    legal_global = _normalize_legal(args.legal)

    if args.csv:
        X = np.loadtxt(args.csv, delimiter=",", dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != in_dim:
            raise ValueError(f"CSV has {X.shape[1]} columns, but model expects {in_dim}")

        legal_per_row = None
        if args.legal_csv:
            legal_per_row = load_legal_per_row_from_csv(args.legal_csv)
            if len(legal_per_row) != X.shape[0]:
                raise ValueError(f"--legal_csv rows ({len(legal_per_row)}) != samples in --csv ({X.shape[0]})")

        with torch.no_grad():
            logits = model(torch.from_numpy(X).float()).numpy()

        for i in range(X.shape[0]):
            lt = legal_per_row[i] if legal_per_row is not None else legal_global
            chosen, probs = pick_type_with_reveal_policy(logits[i], lt, mode=prefer_mode, near=near)
            top3 = np.argsort(-probs)[:3]
            print(f"{i}\t{chosen}\t(best={classes[int(np.argmax(probs))]})\t" +
                  ", ".join(f"{classes[j]}:{probs[j]:.3f}" for j in top3))

    elif args.vector:
        x = parse_vector(args.vector)
        with torch.no_grad():
            logits = model(torch.from_numpy(x.reshape(1,-1)).float())[0]
        chosen, probs = pick_type_with_reveal_policy(logits, legal_global, mode=prefer_mode, near=near)
        top3 = np.argsort(-probs)[:3]
        print(f"pred: {chosen}  (best={classes[int(np.argmax(probs))]})")
        print("top3:", ", ".join(f"{classes[i]}:{probs[i]:.3f}" for i in top3))
    else:
        print("Provide --vector \"v1,...,v36\" or --csv path/to/file.csv")
        sys.exit(1)

# ------------------ CLI ------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_eval = sub.add_parser("eval", help="Evaluate on validation split")
    ap_eval.add_argument("--data_dir", required=True)
    ap_eval.add_argument("--model", required=True)
    ap_eval.add_argument("--batch_size", type=int, default=8192)
    ap_eval.add_argument("--val_size", type=int, default=200_000)
    ap_eval.add_argument("--out_csv", type=str, default=None, help="Save CSVs (per-class + confusions)")
    # Ajout des options de règle aussi pour eval :
    ap_eval.add_argument("--prefer_reveal", choices=["none","always","near_top"], default="none",
                         help="Règle de décision : 'Reveal' prioritaire (none | always | near_top)")
    ap_eval.add_argument("--near", type=float, default=0.05, help="Marge near_top (ex. 0.05 = 5%)")
    ap_eval.add_argument("--legal", type=str, default=None,
                         help="Liste globale de types légaux, ex. 'Reveal,PileStack'. Si absent -> tout légal.")
    ap_eval.add_argument("--legal_csv", type=str, default=None,
                         help="Fichier texte : une ligne par sample, ex. 'Reveal,PileStack'. Vide=Tout légal.")
    ap_eval.set_defaults(func=cmd_eval)

    ap_inf = sub.add_parser("infer", help="Infer on a vector or CSV")
    ap_inf.add_argument("--model", required=True)
    ap_inf.add_argument("--vector", type=str, help='Comma-separated 36 floats')
    ap_inf.add_argument("--csv", type=str, help='CSV file (N rows x 36 cols)')
    ap_inf.add_argument("--prefer_reveal", choices=["none","always","near_top"], default="none",
                        help="Règle de décision : 'Reveal' prioritaire (none | always | near_top)")
    ap_inf.add_argument("--near", type=float, default=0.05, help="Marge near_top (ex. 0.05 = 5%)")
    ap_inf.add_argument("--legal", type=str, default=None,
                        help="Liste globale de types légaux, ex. 'Reveal,PileStack'. Si absent -> tout légal.")
    ap_inf.add_argument("--legal_csv", type=str, default=None,
                        help="Fichier texte : une ligne par sample, ex. 'Reveal,PileStack'. Vide=Tout légal.")
    ap_inf.set_defaults(func=cmd_infer)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
