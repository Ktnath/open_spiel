#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rejoue les solutions 'solve' de lonelybot et mesure, pour chaque Tableau→Tableau (TT),
si le coup révèle une carte (nb de cartes face cachée diminue dans la colonne source).

Correctifs :
- capture stdout + stderr (certaines builds écrivent sur stderr),
- regex plus tolérantes pour la "ligne standardisée" (flèches ▸, ->, →, ▶, etc.),
- option --debug pour dumper un extrait si rien n’est détecté.

Usage (exemple) :
  python solve_reveal_sampler.py --n 50 --draw 1 --seed_type default ^
    --lonecli ".\\lonelybot\\target\\release\\deps\\lonecli.exe" ^
    --csv reveal_stats_draw1_50.csv --debug
"""

import argparse, json, random, re, subprocess, sys
from collections import Counter

# --- Regex -------------------------------------------------------------

# Flèches possibles entre source et destination
ARROWS = r"(?:▸|->|→|▶|›|►)"
# Carte : rang + couleur (unicode). Rangs: A 2..9 10 J Q K (certains logs utilisent 'T' pour 10).
RANK = r"(?:A|[2-9]|10|T)"
SUIT_U = r"[♠♥♦♣]"
SUIT_L = {"♠":"S","♥":"H","♦":"D","♣":"C"}

# Mouvement standardisé : "A♦:6▸♦" ou "10♣:D->3", etc.
STD_MOVE_RE = re.compile(
    rf"({RANK})({SUIT_U}):([D1-7{SUIT_U}])\s*{ARROWS}\s*([D1-7{SUIT_U}])"
)

# Token 'R' dans la séquence compressée (info indicative)
R_TOKEN_RE  = re.compile(r"\bR\b")

# --- Utilitaires -------------------------------------------------------

def run_lonecli(lonecli, args, timeout=60):
    """Exécute lonecli et retourne stdout+stderr concaténés."""
    p = subprocess.run([lonecli] + args, capture_output=True, text=True, timeout=timeout)
    # On concatène toujours stdout+stderr, certaines builds écrivent sur stderr.
    out = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
    if p.returncode != 0 and not out.strip():
        raise RuntimeError(f"lonecli {' '.join(args)} failed: rc={p.returncode}")
    return out

def parse_initial_board_from_json(txt):
    """JSON 'print' : tableau piles avec codes 'KC' (up) / '6s' (down)."""
    state = {
        'tableau': [],
        'foundation': {s: [] for s in "SHDC"},
        'stock': []
    }
    data = json.loads(txt)
    # Clés possibles suivant la version
    piles = data.get("tableau piles") or data.get("tableau_piles") or data.get("tableau")
    if piles is None:
        raise ValueError("JSON inattendu (pas de 'tableau piles' / 'tableau_piles' / 'tableau')")
    for pile in piles:
        col = []
        for code in pile:
            rank = code[:-1]   # ex: "10", "A", "K", "6"
            suit = code[-1]    # ex: 'C','c','S','s',...
            up = suit.isupper()
            s = suit.upper()
            if rank == "1": rank = "A"  # fallback
            if rank == "T": rank = "10"
            col.append({'r': rank, 's': s, 'up': up})
        state['tableau'].append(col)
    # (fondations/stock pas nécessaires pour compter les TT qui révèlent)
    return state

def parse_std_moves(text):
    """Extrait [(rank, suit_letter, src, dst)] depuis la ligne standardisée."""
    moves = []
    for m in STD_MOVE_RE.findall(text):
        rank, u_suit, src, dst = m
        suit = SUIT_L.get(u_suit, None)
        if not suit:
            continue
        # normaliser rang
        if rank == "T": rank = "10"
        moves.append((rank, suit, src, dst))
    return moves

def top_is_face_down(col):
    return (len(col) > 0 and not col[-1]['up'])

def flip_top_if_face_down(col):
    if top_is_face_down(col):
        col[-1]['up'] = True
        return True
    return False

def find_card_index(col, rank, suit):
    for i, c in enumerate(col):
        if c['r'] == rank and c['s'] == suit:
            return i
    return None

def apply_move(state, rank, suit, src, dst):
    """Applique un coup minimal pour suivre l’évolution des tableaux.
       Renvoie {'is_tt': bool, 'reveal': bool}."""
    res = {'is_tt': False, 'reveal': False}
    T = state['tableau']

    is_tab = lambda x: x.isdigit() and 1 <= int(x) <= 7
    is_fnd = lambda x: x in "SHDC"
    is_deck = lambda x: x == 'D'
    # Harmoniser SUIT unicode possibles en lettres (si jamais src/dst sont des ♠♥♦♣)
    if src in SUIT_L: src = SUIT_L[src]
    if dst in SUIT_L: dst = SUIT_L[dst]

    if is_tab(src) and is_tab(dst):
        si, di = int(src)-1, int(dst)-1
        col_s, col_d = T[si], T[di]
        hidden_before = sum(1 for c in col_s if not c['up'])

        idx = find_card_index(col_s, rank, suit)
        if idx is None:
            # non critique : on marque TT mais sans décision sur reveal
            res['is_tt'] = True
            return res
        moving = col_s[idx:]
        del col_s[idx:]
        col_d.extend(moving)

        flipped = flip_top_if_face_down(col_s)
        hidden_after = sum(1 for c in col_s if not c['up'])

        res['is_tt'] = True
        res['reveal'] = (hidden_after < hidden_before) or flipped
        return res

    # Les autres coups : maj minimale
    if is_tab(src) and is_fnd(dst):
        si = int(src)-1
        col = T[si]
        if col and col[-1]['r'] == rank and col[-1]['s'] == suit:
            col.pop()
            flip_top_if_face_down(col)
        return res

    if is_deck(src) and is_tab(dst):
        di = int(dst)-1
        T[di].append({'r': rank, 's': suit, 'up': True})
        return res

    if is_deck(src) and is_fnd(dst):
        return res

    if is_fnd(src) and is_tab(dst):
        di = int(dst)-1
        T[di].append({'r': rank, 's': suit, 'up': True})
        return res

    return res

def analyze_one(lonecli, seed_type, seed, draw, debug=False):
    # 1) solve -> extraire moves standardisés + tokens 'R'
    solve_out = run_lonecli(lonecli, ["solve", seed_type, str(seed), str(draw)])
    std_moves = parse_std_moves(solve_out)
    r_tokens = len(R_TOKEN_RE.findall(solve_out))

    if not std_moves:
        if debug:
            # dump un petit extrait pour inspection
            sample = solve_out[:1200].replace("\r","")
            with open(f"_solve_dump_{seed}.txt", "w", encoding="utf-8") as f:
                f.write(sample)
        return {'seed': seed, 'ok': False, 'reason': 'no_std_moves', 'r_tokens': r_tokens}

    # 2) print -> état initial JSON
    board_txt = run_lonecli(lonecli, ["print", seed_type, str(seed)])
    state = parse_initial_board_from_json(board_txt)

    # 3) rejouer les moves
    tt_total = 0
    tt_reveal = 0
    for rank, suit, src, dst in std_moves:
        info = apply_move(state, rank, suit, src, dst)
        if info['is_tt']:
            tt_total += 1
            if info['reveal']:
                tt_reveal += 1

    return {
        'seed': seed, 'ok': True,
        'tt_total': tt_total, 'tt_reveal': tt_reveal,
        'tt_non_reveal': max(0, tt_total - tt_reveal),
        'r_tokens': r_tokens
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lonecli', required=True, help='Chemin lonecli.exe')
    ap.add_argument('--seed_type', default='default', help='default / solvitaire / klondike-solver / greenfelt / exact / microsoft')
    ap.add_argument('--draw', type=int, default=1, help='1 ou 3')
    ap.add_argument('--n', type=int, default=0, help='Nombre de graines aléatoires à tester')
    ap.add_argument('--seeds', nargs='*', type=int, default=None, help='Liste explicite de graines')
    ap.add_argument('--csv', default=None, help='CSV de sortie (optionnel)')
    ap.add_argument('--debug', action='store_true', help='Dump un extrait solve si pas de std-moves')
    args = ap.parse_args()

    # génère les seeds si --n
    seeds = args.seeds
    if seeds is None:
        if args.n <= 0:
            print("Spécifie --n N ou --seeds ...", file=sys.stderr); sys.exit(1)
        rnd = random.Random(12345)
        seeds = [rnd.randrange(0, 2**31-1) for _ in range(args.n)]

    rows = []
    agg = Counter()
    bad = 0

    for i, sd in enumerate(seeds, 1):
        try:
            res = analyze_one(args.lonecli, args.seed_type, sd, args.draw, debug=args.debug)
        except Exception as e:
            res = {'seed': sd, 'ok': False, 'reason': str(e), 'r_tokens': 0}
        rows.append(res)
        if res.get('ok'):
            agg['tt_total'] += res['tt_total']
            agg['tt_reveal'] += res['tt_reveal']
            agg['tt_non_reveal'] += res['tt_non_reveal']
            agg['r_tokens'] += res['r_tokens']
        else:
            bad += 1
        if i % 25 == 0:
            print(f"[{i}/{len(seeds)}] ok={res.get('ok')} tt={res.get('tt_total',0)} rev={res.get('tt_reveal',0)}")

    print("\n=== Récap global ===")
    print(f"Tests ok: {len(seeds)-bad} / {len(seeds)}")
    print(f"TT total: {agg['tt_total']}")
    print(f"TT qui révèlent: {agg['tt_reveal']}")
    print(f"TT sans révélation: {agg['tt_non_reveal']}")
    print(f"Tokens R (dans solve): {agg['r_tokens']}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seed","ok","tt_total","tt_reveal","tt_non_reveal","r_tokens","reason"])
            for r in rows:
                w.writerow([r.get('seed'), r.get('ok'), r.get('tt_total',''),
                            r.get('tt_reveal',''), r.get('tt_non_reveal',''),
                            r.get('r_tokens',''), r.get('reason','')])
        print(f"CSV écrit → {args.csv}")

if __name__ == "__main__":
    main()
