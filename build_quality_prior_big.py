#!/usr/bin/env python3
import os, re, json, math, glob, sys, argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

# --- Parsing ---------------------------------------------------------------
RE_SOLVABLE = re.compile(r"^\s*Solvable in\s+(\d+)\s+moves", re.IGNORECASE | re.MULTILINE)
# tokens de la "notation spécialisée" (ordre de coups)
RE_TOKENS   = re.compile(r"\b(R|DP|DS|PS|SP)\b")

MAP = {
    "R":  "Reveal",
    "DP": "DeckPile",
    "DS": "DeckStack",
    "PS": "PileStack",      # pas de libellé séparé "PileStackReveal" dans solve → on mappe sur PileStack
    "SP": "StackPile",
}

def parse_one(path, scheme="flat", gamma=0.98):
    """
    Retourne (counts: Counter[str->float], solved: bool, moves: int)
    scheme:
      - 'flat'           : +1 par occurrence
      - 'episode_norm'   : normalise par nb. de tokens de la solution (chaque partie pèse ~1)
      - 'presence'       : +1 si le type apparaît au moins 1 fois dans la solution
      - 'early_discount' : poids gamma^t pour le t-ième coup (favorise les coups précoces)
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception:
        return Counter(), False, 0

    m = RE_SOLVABLE.search(text)
    if not m:
        return Counter(), False, 0  # "Impossible"
    moves_total = int(m.group(1))

    # Récupère tous les tokens (dans l'ordre d'apparition)
    toks = RE_TOKENS.findall(text)
    if not toks:
        return Counter(), True, moves_total

    # pondération
    c = Counter()
    if scheme == "flat":
        for t in toks:
            c[MAP[t]] += 1.0

    elif scheme == "episode_norm":
        n = float(len(toks))
        for t in toks:
            c[MAP[t]] += 1.0 / n

    elif scheme == "presence":
        seen = set()
        for t in toks:
            seen.add(MAP[t])
        for k in seen:
            c[k] += 1.0

    elif scheme == "early_discount":
        # gamma^t, t = 0.. (favorise les premiers coups des solutions)
        for idx, t in enumerate(toks):
            c[MAP[t]] += (gamma ** idx)

    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    return c, True, moves_total


def merge_counters(big: Counter, small: Counter):
    for k, v in small.items():
        big[k] += v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="lb_out_solve1", help="Dossier des solve_*.txt")
    ap.add_argument("--pattern", default="solve_*.txt", help="Motif des fichiers à lire")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Nb de processus")
    ap.add_argument("--scheme", choices=["flat", "episode_norm", "presence", "early_discount"],
                    default="early_discount", help="Schéma de pondération")
    ap.add_argument("--gamma", type=float, default=0.98, help="Facteur pour early_discount")
    ap.add_argument("--limit", type=int, default=0, help="Limite max de fichiers (0 = pas de limite)")
    ap.add_argument("--out_json", default="prior_type_quality.json", help="Fichier de sortie JSON normalisé")
    ap.add_argument("--out_counts", default="prior_type_quality_counts.json", help="Comptages bruts (pour debug)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        print(f"[ERR] Aucun fichier trouvé dans {args.in_dir} avec pattern {args.pattern}")
        sys.exit(1)

    print(f"[INFO] Lecture de {len(files)} fichiers avec scheme={args.scheme} (workers={args.workers})")

    total_counts = Counter()
    solved_n = 0
    moves_list = []

    work = partial(parse_one, scheme=args.scheme, gamma=args.gamma)

    # IO + un peu de CPU → ProcessPoolExecutor OK (sinon ThreadPoolExecutor si tu préfères)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, p): p for p in files}
        for i, fut in enumerate(as_completed(futs), 1):
            c, solved, mv = fut.result()
            if solved:
                solved_n += 1
                moves_list.append(mv)
            merge_counters(total_counts, c)
            if i % 5000 == 0 or i == len(files):
                print(f"[{i}/{len(files)}] cumul_solved={solved_n}  counts={dict(total_counts)}")

    # Sanity
    if not total_counts:
        print("[ERR] Total counts vide (aucune solution ou parsing KO).")
        sys.exit(1)

    # Lissage log + normalisation [0,1]
    s = sum(total_counts.values())
    prior_tmp = {k: math.log(1.0 + 1000.0 * (v / s)) for k, v in total_counts.items()}
    mn, mx = min(prior_tmp.values()), max(prior_tmp.values())
    prior = {k: (v - mn) / (mx - mn) if mx > mn else 0.0 for k, v in prior_tmp.items()}

    # Option compat : refléter PileStack → PileStackReveal s'il n'existe pas
    if "PileStack" in prior and "PileStackReveal" not in prior:
        prior["PileStackReveal"] = prior["PileStack"]

    with open(args.out_counts, "w", encoding="utf-8") as f:
        json.dump(total_counts, f, indent=2, ensure_ascii=False)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(prior, f, indent=2, ensure_ascii=False)

    # Stats rapides
    moves_avg = (sum(moves_list) / len(moves_list)) if moves_list else 0
    print(f"\nOK ✓  fichiers={len(files)}  solvables={solved_n}  "
          f"moves_avg={moves_avg:.1f}  scheme={args.scheme}")
    print("Prior qualité (trié):")
    for k, v in sorted(prior.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18s} -> {v:.3f}")


if __name__ == "__main__":
    main()
