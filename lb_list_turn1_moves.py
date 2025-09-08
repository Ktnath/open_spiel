# lb_list_turn1_moves.py
import argparse, json, os, re, subprocess, sys, shutil, csv, glob
from pathlib import Path

KNOWN_TYPES = {"DeckPile","DeckStack","Reveal","PileStack","PileStackReveal","StackPile"}

def load_lb_init(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read().strip())

def is_face_up(card: str) -> bool:
    # Conventions LonelyBot: la lettre de couleur (dernier caractère) en MAJUSCULE => face visible
    return card[-1].isupper()

def rank_of(card: str) -> str:
    return card[:-1].upper()

def detect_types_t1_heuristic(state_json):
    tableau = state_json["tableau piles"]
    waste   = state_json.get("waste", [])
    legal = set()

    if waste:
        legal.update(("DeckPile","DeckStack"))

    # Reveal: si sommet de pile est face down
    for pile in tableau:
        if pile and not is_face_up(pile[-1]):
            legal.add("Reveal")

    # PileStack / PileStackReveal: par ex. un As sur le sommet
    for pile in tableau:
        if not pile: 
            continue
        top = pile[-1]
        if not is_face_up(top):
            continue
        if rank_of(top) == "A":
            hidden_below = any(not is_face_up(c) for c in pile[:-1])
            legal.add("PileStackReveal" if hidden_below else "PileStack")

    return sorted(legal)

def run(cmd, timeout=180):
    return subprocess.run(
        cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace"
    )

def seed_from_filename(p: str):
    m = re.search(r'(\d+)', os.path.basename(p))
    return int(m.group(1)) if m else None

def parse_first_move_from_solve(out: str):
    # Essaie de repérer une ligne contenant un type connu
    for l in (ln.strip() for ln in out.splitlines() if ln.strip()):
        for t in KNOWN_TYPES:
            if t in l:
                return l
        if re.search(r'\bto\b|\b->\b|Pile|Stack|Reveal|Deck', l, re.IGNORECASE):
            return l
    return None

def parse_types_from_graph_csv(csv_path: str):
    types = set()
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        idx_type = None
        if header:
            low = [h.strip().lower() for h in header]
            for i,h in enumerate(low):
                if h in ("type","move_type","edge_type","ty"):
                    idx_type = i
                    break
        for row in reader:
            if not row:
                continue
            if idx_type is not None and idx_type < len(row):
                t = row[idx_type].strip()
                if t in KNOWN_TYPES:
                    types.add(t)
            else:
                for cell in row:
                    c = cell.strip()
                    if c in KNOWN_TYPES:
                        types.add(c)
    return types

def find_graph_csv(outdir: Path, seed: int):
    pats = [f"graph_K1-{seed}.csv", f"K1-{seed}.csv", f"edges_K1-{seed}.csv", f"*K1*{seed}*.csv"]
    for pat in pats:
        m = list(outdir.rglob(pat))
        if m:
            return m[0]
    # fallback: n’importe quel CSV contenant 'K1'
    m = [p for p in outdir.rglob("*.csv") if "K1" in p.name]
    return m[0] if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lb_init", required=True, help="Chemin vers init_XXXXX.txt (LonelyBot JSON)")
    ap.add_argument("--lonecli", required=True, help="Chemin vers lonecli.exe")
    ap.add_argument("--draw", type=int, default=1, help="Draw step (1 ou 3)")
    ap.add_argument("--seed", type=int, default=None, help="Override du seed (sinon pris dans le nom de fichier)")
    ap.add_argument("--graph_dir", default="lb_graph_out", help="Répertoire local où écrire le CSV K1")
    args = ap.parse_args()

    state = load_lb_init(args.lb_init)
    seed = args.seed if args.seed is not None else seed_from_filename(args.lb_init)
    print(f"[LB] seed={seed} draw={args.draw}\n")

    print("=== ETAT LONELYBOT ===")
    print(json.dumps(state, ensure_ascii=False))
    print()

    # Heuristique T1 (toujours affichée)
    heur = detect_types_t1_heuristic(state)
    print("=== TYPES HEURISTIQUES DISPONIBLES AU TOUR 1 ===")
    print(", ".join(heur) if heur else "(aucun via heuristique)")
    print()

    # solve (conseillé: ...\\target\\release\\deps\\lonecli.exe)
    print("=== 1er COUP CHOISI PAR LE SOLVER (solve) ===")
    rc = run([args.lonecli, "--version"]).returncode  # ping
    # Appel solve
    proc = run([args.lonecli, "solve", "klondike-solver", str(seed), str(args.draw)])
    if "Run in " in proc.stdout and not parse_first_move_from_solve(proc.stdout):
        print("(Ton binaire semble n’imprimer que le timing. Essaie la version `deps\\lonecli.exe`.)")
    fm = parse_first_move_from_solve(proc.stdout)
    print(fm if fm else (proc.stdout.splitlines()[0] if proc.stdout.strip() else "(aucune sortie)"))
    if proc.stderr.strip():
        print("stderr:", proc.stderr.strip()[:300])
    print()

    # graph K1 → CSV dans un dossier local sûr
    print("=== COUPS DISPONIBLES AU TOUR 1 (LonelyBot / graph) ===")
    base_out = Path(args.graph_dir)
    base_out.mkdir(parents=True, exist_ok=True)
    outdir = base_out / f"seed_{seed}"
    if outdir.exists():
        shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(parents=True, exist_ok=True)

    tried = []
    cmds = [
        [args.lonecli, "graph", "klondike-solver", str(seed), str(args.draw), str(outdir), "--limit", "1"],
        [args.lonecli, "graph", "klondike-solver", str(seed), str(args.draw), str(outdir), "-l", "1"],
        [args.lonecli, "graph", "klondike-solver", str(seed), str(args.draw), str(outdir)],
    ]
    csv_path = None
    last_err = ""
    for cmd in cmds:
        tried.append(" ".join(cmd))
        p = run(cmd)
        last_err = p.stderr
        csv = find_graph_csv(outdir, seed)
        if csv:
            csv_path = csv
            break

    if not csv_path:
        print("(aucun CSV K1 trouvé – commandes essayées :)")
        for t in tried:
            print("  ", t)
        if last_err.strip():
            print("stderr last:", last_err.strip()[:400])
    else:
        types = parse_types_from_graph_csv(csv_path)
        print(", ".join(sorted(types)) if types else "(CSV K1 trouvé, mais aucun type reconnu)")
        # print("CSV:", csv_path)  # décommente si besoin

if __name__ == "__main__":
    main()
