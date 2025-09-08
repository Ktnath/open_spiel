# lb_replay_seq_make.py
# Génère des shards NPZ pour BC séquentiel à partir de lb_il/{init_*.json,solve_*.txt}
# - Parse la trace compacte des solve_* en extrayant PS/DP/DS/R/SP
# - Compacte PS suivi de R => label "Reveal"
# - Construit des features 36D: one-hot des 7 types précédents (+biais)
# - Sauvegarde des shards ~200k pas chacun avec champs: X (N,36), y (N,), classes (5,)

import os, re, json, glob, argparse, numpy as np
from multiprocessing import Pool
from collections import Counter, defaultdict

CLASSES = ['DeckPile','DeckStack','Reveal','PileStack','StackPile']
TYPE2ID = {n:i for i,n in enumerate(CLASSES)}
KEEP_SIGILS = {'PS','DP','DS','R','SP'}  # PileStack, DeckPile, DeckStack, Reveal, StackPile (rare)

def find_pairs(lb_dir):
    inits = {int(os.path.splitext(os.path.basename(p))[0].split('_')[1]): p
             for p in glob.glob(os.path.join(lb_dir, 'init_*.json'))}
    solves = {int(os.path.splitext(os.path.basename(p))[0].split('_')[1]): p
             for p in glob.glob(os.path.join(lb_dir, 'solve_*.txt'))}
    common = sorted(set(inits.keys()) & set(solves.keys()))
    return [(s, inits[s], solves[s]) for s in common]

def parse_solve_types(solve_path):
    """Extrait la séquence de types à partir du solve_*.txt (trace compacte).
       On prend tous les tokens majuscules de 1-3 lettres et on filtre KEEP_SIGILS.
    """
    try:
        txt = open(solve_path, 'r', encoding='utf-8', errors='ignore').read()
    except:
        txt = open(solve_path, 'rb').read().decode('utf-8', 'ignore')
    toks = re.findall(r"\b[A-Z]{1,3}\b", txt)
    types = [t for t in toks if t in KEEP_SIGILS]
    if not types:
        return []
    # Compacter PS + R ==> 'Reveal' (étiquette 2). On supprime les R consommés.
    compact = []
    i = 0
    while i < len(types):
        t = types[i]
        if t == 'PS' and i+1 < len(types) and types[i+1] == 'R':
            compact.append('Reveal')
            i += 2
        elif t == 'R':
            # R orphelin, on l’ignore (c’est un effet, pas un choix)
            i += 1
        else:
            # Map brut:
            if t == 'PS': compact.append('PileStack')
            elif t == 'DP': compact.append('DeckPile')
            elif t == 'DS': compact.append('DeckStack')
            elif t == 'SP': compact.append('StackPile')
            else:
                # Non attendu, skip
                pass
            i += 1
    return compact

def one_hot_seq_context(prev_ids, K=7, n_types=5):
    """Concat one-hot des K derniers ids (pad 0 vecteur si manquant) + biais => (K*n_types + 1,)"""
    vec = np.zeros(K * n_types + 1, dtype=np.float32)
    # position par pas: block k -> indices [k*n_types : (k+1)*n_types]
    for k in range(K):
        if k < len(prev_ids):
            tid = prev_ids[-1-k]  # plus récent en premier bloc
            if 0 <= tid < n_types:
                vec[k*n_types + tid] = 1.0
    vec[-1] = 1.0  # biais
    return vec

def make_examples_for_seed(args):
    seed, init_path, solve_path = args
    types = parse_solve_types(solve_path)
    if not types:
        return None  # rien à garder

    # Construit (X,y) par glissement: prédire t à partir des 7 types précédents
    ids = []
    bad = 0
    for t in types:
        if t not in TYPE2ID:
            bad += 1
            continue
        ids.append(TYPE2ID[t])
    if len(ids) < 2:
        return None

    X_list, y_list = [], []
    prev = []
    for tid in ids:
        x = one_hot_seq_context(prev, K=7, n_types=len(CLASSES))
        X_list.append(x)
        y_list.append(tid)
        prev.append(tid)
    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return (seed, X, y)

def shard_writer(all_X, all_y, out_dir, shard_idx):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"seq_{shard_idx:03d}.npz")
    np.savez_compressed(path, X=all_X, y=all_y, classes=np.array(CLASSES, dtype=object))
    return path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lb_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Limiter le nb de seeds (0 = tout)")
    ap.add_argument("--shard_size", type=int, default=200_000)
    args = ap.parse_args()

    pairs = find_pairs(args.lb_dir)
    if args.limit and args.limit < len(pairs):
        pairs = pairs[:args.limit]
    print(f"Seeds avec init+solve: {len(pairs)}")

    # parallélise
    ex_list = []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(make_examples_for_seed, pairs, chunksize=64), 1):
                if res is not None:
                    ex_list.append(res)
                if i % 2000 == 0:
                    kept = sum(1 for r in ex_list)
                    steps = sum(r[1].shape[0] for r in ex_list)
                    print(f"[{i}/{len(pairs)}] episodes_kept={kept} steps_total={steps}")
    else:
        for i, p in enumerate(pairs, 1):
            res = make_examples_for_seed(p)
            if res is not None:
                ex_list.append(res)
            if i % 2000 == 0:
                kept = sum(1 for r in ex_list)
                steps = sum(r[1].shape[0] for r in ex_list)
                print(f"[{i}/{len(pairs)}] episodes_kept={kept} steps_total={steps}")

    # concat & sharder
    total_steps = 0
    shard_idx = 0
    buf_X, buf_y = [], []
    for _, X, y in ex_list:
        buf_X.append(X); buf_y.append(y)
        total_steps += len(y)
        if sum(len(a) for a in buf_y) >= args.shard_size:
            Xc = np.concatenate(buf_X, axis=0); yc = np.concatenate(buf_y, axis=0)
            shard_writer(Xc, yc, args.out_dir, shard_idx)
            print(f"[SHARD {shard_idx:03d}] saved {len(yc)} steps")
            shard_idx += 1
            buf_X, buf_y = [], []

    if buf_y:
        Xc = np.concatenate(buf_X, axis=0); yc = np.concatenate(buf_y, axis=0)
        shard_writer(Xc, yc, args.out_dir, shard_idx)
        print(f"[SHARD {shard_idx:03d}] saved {len(yc)} steps")

    print(f"FIN ✓ steps_total={total_steps} shards in {args.out_dir}")

if __name__ == "__main__":
    main()
