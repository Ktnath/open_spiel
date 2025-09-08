# make_bc_firstmove.py
# Dataset "Behavior Cloning" pour prédire le TYPE du 1er coup (Draw-1).
# Lit:  lb_il/init_<seed>.json  + lb_il/solve_<seed>.txt
# Ecrit: shards .npz dans bc_firstmove_shards/

import argparse, json, re, os, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

MOVE_MAP = {
    "DP":"DeckPile", "DS":"DeckStack", "PS":"PileStack", "SP":"StackPile", "R":"Reveal",
    "DeckPile":"DeckPile", "DeckStack":"DeckStack", "PileStack":"PileStack",
    "StackPile":"StackPile", "Reveal":"Reveal",
}
CLASSES = ["DeckPile","DeckStack","Reveal","PileStack","StackPile"]  # 5 classes courantes

def parse_first_move(solve_text: str):
    # Accepte abréviations DP/DS/PS/SP/R ou noms complets.
    # On cherche le premier token de type mouvement.
    # 1) Ligne "Moves: ..." (compacte)
    m = re.search(r"Moves:\s*(.+)", solve_text)
    if m:
        parts = re.split(r"[,\s]+", m.group(1).strip())
        for p in parts:
            if p in MOVE_MAP:
                return MOVE_MAP[p]

    # 2) Tokens mot-à-mot dans le texte
    for tok in re.findall(r"\b(DP|DS|PS|SP|R|DeckPile|DeckStack|PileStack|StackPile|Reveal)\b", solve_text):
        if tok in MOVE_MAP:
            return MOVE_MAP[tok]

    # 3) Rien trouvé
    return None

def safe_len(x, default=0):
    try:
        return len(x)
    except:
        return default

def extract_init_features(js: dict):
    """
    On fabrique un vecteur de features "robuste", sans dépendre trop du schéma.
    Objectif: quelques indicateurs globaux suffisants pour un prior de 1er coup.
    """
    feats = []

    # 1) STOCK & WASTE
    stock = js.get("stock", js.get("Stock", js.get("deck", js.get("Deck", []))))
    waste = js.get("waste", js.get("Waste", js.get("discard", js.get("Discard", []))))
    feats.append(float(safe_len(stock)))
    feats.append(float(safe_len(waste)))

    # 2) FOUNDATIONS (nombre total de cartes posées)
    # Formats possibles: liste de 4 piles (list/list) ou dict par couleur, etc.
    foundations = js.get("foundation", js.get("foundations", js.get("Foundation", js.get("Foundations", []))))
    found_count = 0
    if isinstance(foundations, list):
        for f in foundations:
            found_count += safe_len(f)
    elif isinstance(foundations, dict):
        for _, f in foundations.items():
            found_count += safe_len(f)
    feats.append(float(found_count))

    # 3) TABLEAU
    tableau = (js.get("tableau", None) or js.get("tableaus", None)
               or js.get("piles", None) or js.get("tableau piles", None)
               or js.get("Tableau", None) or js.get("Piles", None))
    # On prend 7 colonnes si possible, sinon on agrège.
    down_total = 0
    up_total = 0
    num_cols = 0
    if isinstance(tableau, list):
        num_cols = len(tableau)
        for col in tableau:
            if isinstance(col, dict):
                downs = col.get("down", col.get("downs", col.get("face_down", [])))
                ups   = col.get("up",   col.get("ups",   col.get("face_up", [])))
                down_total += safe_len(downs)
                up_total   += safe_len(ups)
            elif isinstance(col, list):
                # si liste d’objets cartes; on compte tout en "up" par défaut
                up_total += safe_len(col)
            else:
                # inconnu: ignore
                pass
    feats.append(float(num_cols))
    feats.append(float(down_total))
    feats.append(float(up_total))

    # 4) Indicateur "stock vide"
    feats.append(1.0 if safe_len(stock)==0 else 0.0)

    # 5) Taille brute du JSON (proxy de complexité, robuste à tous schémas)
    feats.append(float(len(json.dumps(js, ensure_ascii=False))))

    # Total ~ 8 features simples et robustes
    return np.array(feats, dtype=np.float32)

def process_seed(pair):
    init_path, solve_path = pair
    try:
        js = json.loads(init_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    solve_txt = solve_path.read_text(encoding="utf-8", errors="replace")

    if "Impossible" in solve_txt:
        return None  # on ne garde que les solvables

    first_move = parse_first_move(solve_txt)
    if first_move is None:
        return None

    y = CLASSES.index(first_move) if first_move in CLASSES else None
    if y is None:
        return None

    x = extract_init_features(js)
    return x, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lb_dir", default="lb_il", type=str, help="Dossier avec init_*.json/solve_*.txt")
    ap.add_argument("--out_dir", default="bc_firstmove_shards", type=str)
    ap.add_argument("--workers", default=8, type=int)
    ap.add_argument("--shard_size", default=100_000, type=int)
    args = ap.parse_args()

    lb_dir = Path(args.lb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Indexe les seeds présents avec les deux fichiers
    solve_files = {int(p.stem.split("_")[1]): p for p in lb_dir.glob("solve_*.txt")}
    init_files  = {int(p.stem.split("_")[1]): p for p in lb_dir.glob("init_*.json")}
    seeds = sorted(set(solve_files.keys()) & set(init_files.keys()))
    print(f"Found {len(seeds)} seeds with both init+solve")

    # Prépare paires
    pairs = [(init_files[s], solve_files[s]) for s in seeds]

    X_buf, y_buf = [], []
    shard_idx = 0
    total_kept = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_seed, p): p for p in pairs}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is None:
                continue
            x, y = res
            X_buf.append(x)
            y_buf.append(y)

            if len(X_buf) >= args.shard_size:
                X = np.stack(X_buf)
                y = np.array(y_buf, dtype=np.int64)
                np.savez_compressed(out_dir / f"firstmove_{shard_idx:03d}.npz", X=X, y=y, classes=CLASSES)
                total_kept += len(X_buf)
                shard_idx += 1
                X_buf, y_buf = [], []

            if (i % 5000) == 0:
                print(f"[{i}/{len(pairs)}] kept={total_kept+len(X_buf)}")

    if X_buf:
        X = np.stack(X_buf)
        y = np.array(y_buf, dtype=np.int64)
        np.savez_compressed(out_dir / f"firstmove_{shard_idx:03d}.npz", X=X, y=y, classes=CLASSES)
        total_kept += len(X_buf)

    print(f"DONE. total examples kept={total_kept}, shards in {out_dir}")

if __name__ == "__main__":
    main()
