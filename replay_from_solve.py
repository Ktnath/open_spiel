#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, csv, re, subprocess, sys, time, threading, queue
from pathlib import Path
from typing import List, Tuple, Optional, Dict

# =========================
# Normalisation encodage
# =========================
def normalize_mojibake(s: str) -> str:
    repl = {
        "â™¦": "♦", "â™£": "♣", "â™¥": "♥", "â™ ": "♠",
        "â–¸": "▸", "Â ": "", "Â": "", "\u00A0": " ",
    }
    out = s
    for bad, good in repl.items():
        out = out.replace(bad, good)
    return out

# =========================
# Parsing de la ligne standardisée (solve)
# =========================
CARD = r'(?:A|K|Q|J|10|[2-9])(?:[♣♦♥♠])'
MOVE = rf'(?:DS|DP|PS|R|SP)\s+{CARD}'
MOVE_RE = re.compile(MOVE)

def preprocess_wrapped_lines(text: str) -> str:
    t = normalize_mojibake(text)
    t = re.sub(r',\s*\n\s*(?=(?:DS|DP|PS|R|SP)\s+(?:A|K|Q|J|10|[2-9]))', ', ', t)
    return t

def find_standard_moves_line(text: str) -> Optional[str]:
    best_line, best_count = None, 0
    for raw in text.splitlines():
        line = normalize_mojibake(raw.strip())
        if not line:
            continue
        hits = MOVE_RE.findall(line)
        if len(hits) > best_count:
            best_line, best_count = line, len(hits)
    return best_line

def parse_moves(line: str) -> List[Tuple[str, str]]:
    moves: List[Tuple[str, str]] = []
    for chunk in [c.strip() for c in line.split(',') if c.strip()]:
        m = re.match(r'^(DS|DP|PS|R|SP)\s+((?:A|K|Q|J|10|[2-9])[♣♦♥♠])$', chunk)
        if m:
            moves.append((m.group(1), m.group(2)))
        else:
            m2 = MOVE_RE.search(chunk)
            if m2:
                m3 = re.match(r'^(DS|DP|PS|R|SP)\s+((?:A|K|Q|J|10|[2-9])[♣♦♥♠])$', m2.group(0))
                if m3:
                    moves.append((m3.group(1), m3.group(2)))
    return moves

# =========================
# Lonecli solve & play
# =========================
def run_lonecli_solve(lonecli: str, seed_type: str, seed: int, draw: int) -> str:
    cmd = [lonecli, "solve", seed_type, str(seed), str(draw)]
    res = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="ignore", check=False,
    )
    return preprocess_wrapped_lines(res.stdout)

# Exemple d’option dans play: "0.PS A♦, 1.DS 2♦, ..."
ANY_OPT_RE = re.compile(
    rf'(\d+)\.(DS|DP|PS|R|SP)\s+((?:A|K|Q|J|10|[2-9])[♣♦♥♠])'
)

def start_lonecli_play(lonecli: str, seed_type: str, seed: int, draw: int) -> subprocess.Popen:
    cmd = [lonecli, "play", seed_type, str(seed), str(draw)]
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1,  # line buffered si possible
    )
    return p

class LineReader:
    """Lit stdout de façon asynchrone pour éviter tout blocage."""
    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.q: "queue.Queue[str]" = queue.Queue()
        self._alive = True
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        if not self.proc.stdout:
            self._alive = False
            return
        for raw in iter(self.proc.stdout.readline, ''):
            self.q.put(normalize_mojibake(raw.rstrip("\r\n")))
        self._alive = False

    def drain(self, max_lines: int = 2000) -> List[str]:
        lines = []
        for _ in range(max_lines):
            try:
                lines.append(self.q.get_nowait())
            except queue.Empty:
                break
        return lines

    @property
    def alive(self) -> bool:
        return self._alive

def gather_options_from_text(text: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for m in ANY_OPT_RE.finditer(text):
        idx, verb, card = m.group(1), m.group(2), m.group(3)
        mapping[f"{verb} {card}"] = idx
    return mapping

# Heuristiques pour extraire le “bloc plateau” (entête "1.  2.  3. ...", grille de cartes, etc.)
BOARD_HDR_RE = re.compile(r'^\s*(?:\d+\.\s*){3,}\s*$')
OPTIONS_LINE_HINT_RE = re.compile(r'>\d+\s+(?:A|K|Q|J|10|[2-9])')  # la ligne avec ">0 3♦ >1 K♣ ..."

def extract_board_block(text: str, fallback_last_lines: int = 20) -> str:
    lines = [ln for ln in text.splitlines()]
    # Cherche le dernier header "1.  2.  3.  4. ..."
    hdr_idx = -1
    for i, ln in enumerate(lines):
        if BOARD_HDR_RE.match(ln.strip()):
            hdr_idx = i
    if hdr_idx >= 0:
        block = []
        for ln in lines[hdr_idx:]:
            # arrêt si on retombe sur une nouvelle ligne d’options condensées type ">0 ..."
            if OPTIONS_LINE_HINT_RE.search(ln):
                break
            block.append(ln)
        # Nettoie les blancs du début/fin
        while block and not block[0].strip():
            block.pop(0)
        while block and not block[-1].strip():
            block.pop()
        if block:
            return "\n".join(block)
    # fallback: dernières lignes “parlantes”
    chunk = [ln for ln in lines if ln.strip()]
    return "\n".join(chunk[-fallback_last_lines:]) if chunk else ""

def pump_until_options(reader: LineReader, proc: subprocess.Popen, hard_timeout: float = 6.0, verbose: bool = False):
    """
    Accumule la sortie jusqu’à détecter des options "i.VERB CARD".
    Retourne (options_map, full_collected_text_depuis_le_dernier_appel).
    Si rien n’apparaît au bout de ~1s, envoie un ENTER pour réveiller l’UI.
    """
    collected: List[str] = []
    start = time.time()
    poked = False
    while True:
        new_lines = reader.drain()
        if new_lines:
            collected.extend(new_lines)
            joined = "\n".join(new_lines)
            opts = gather_options_from_text(joined)
            if opts:
                # petite fenêtre pour capter la ligne complète d’options
                end_wait = time.time() + 0.3
                while time.time() < end_wait:
                    more = reader.drain()
                    if not more:
                        time.sleep(0.05)
                        continue
                    collected.extend(more)
                    opts.update(gather_options_from_text("\n".join(more)))
                return opts, "\n".join(collected)

        elapsed = time.time() - start
        if not poked and elapsed > 1.0:
            if proc.stdin:
                try:
                    proc.stdin.write("\n")  # “poke” l’UI
                    proc.stdin.flush()
                    poked = True
                    if verbose:
                        print("[poke] (Enter)")
                except BrokenPipeError:
                    pass

        if elapsed > hard_timeout:
            if verbose and collected:
                print("[debug] Aucun choix détecté. Dernières lignes :")
                for ln in collected[-20:]:
                    print("  " + ln)
            return {}, "\n".join(collected)

        time.sleep(0.05)

def send_choice(proc: subprocess.Popen, idx: str) -> None:
    if proc.stdin is None:
        return
    proc.stdin.write(idx + "\n")
    proc.stdin.flush()

# =========================
# CSV
# =========================
def write_csv(path: Path, moves: List[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "verb", "card", "rank", "suit"])
        for i, (verb, card) in enumerate(moves, start=1):
            w.writerow([i, verb, card, card[:-1], card[-1]])

# =========================
# MAIN
# =========================
def main():
    ap = argparse.ArgumentParser(description="Rejoue automatiquement la séquence standardisée dans lonecli play, avec affichage du plateau.")
    ap.add_argument("--lonecli", required=True, help="Chemin vers lonecli.exe")
    ap.add_argument("--seed_type", default="default", help="default | solvitaire | klondike-solver | greenfelt | exact | microsoft")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--draw", type=int, default=1, help="Draw step (1 ou 3)")
    ap.add_argument("--out_csv", type=str, default=None, help="Sauvegarder la séquence standardisée en CSV")
    ap.add_argument("--show", action="store_true", help="Afficher la progression (coups envoyés)")
    ap.add_argument("--show_state", action="store_true", help="Afficher un snapshot d’état du plateau après chaque coup")
    ap.add_argument("--state_lines", type=int, default=40, help="Nb max de lignes à afficher pour le snapshot si extraction échoue")
    ap.add_argument("--sleep", type=float, default=0.0, help="Pause (s) entre deux coups")
    args = ap.parse_args()

    # 1) Récupérer la séquence via 'solve'
    stdout = run_lonecli_solve(args.lonecli, args.seed_type, args.seed, args.draw)
    std_line = find_standard_moves_line(stdout)
    if not std_line:
        dump = Path(f"_solve_dump_{args.seed}.txt")
        dump.write_text(stdout, encoding="utf-8")
        print("Aucun coup standardisé trouvé dans la sortie 'solve'.")
        print("Astuce : seed non solvable, build sans ligne standardisée, ou encodage cassé.")
        print(f"Dump écrit : {dump.name}")
        sys.exit(1)

    std_line = normalize_mojibake(std_line)
    moves = parse_moves(std_line)
    if not moves:
        dump = Path(f"_solve_dump_{args.seed}.txt")
        dump.write_text(stdout, encoding="utf-8")
        print("Ligne standardisée trouvée, mais aucun move parsé.")
        print(f"Dump écrit : {dump.name}")
        print("Ligne candidate :")
        print(std_line)
        sys.exit(1)

    if args.out_csv:
        write_csv(Path(args.out_csv), moves)

    print(f"Rejeu seed={args.seed} type={args.seed_type} draw={args.draw}  |  {len(moves)} coups standardisés")

    # 2) Lancer 'play'
    proc = start_lonecli_play(args.lonecli, args.seed_type, args.seed, args.draw)
    reader = LineReader(proc)

    # Première attente d’options (état initial)
    current_opts, before_chunk = pump_until_options(reader, proc, hard_timeout=8.0, verbose=False)
    if not current_opts:
        print("Impossible d’obtenir la première liste d’options dans 'play'.")
        try:
            if proc.stdin: proc.stdin.close()
        except Exception: pass
        try:
            proc.terminate()
        except Exception: pass
        try:
            proc.wait(timeout=2)
        except Exception: pass
        sys.exit(2)

    ok = 0
    for i, (verb, card) in enumerate(moves, start=1):
        key = f"{verb} {card}"
        idx = current_opts.get(key)

        if idx is None:
            print(f"[{i}/{len(moves)}] ÉCHEC : '{key}' absent des options.")
            if current_opts:
                print("Options vues : " + ", ".join([f"{k}→{v}" for k, v in current_opts.items()]))
            else:
                print("Aucune option détectée (timeout).")
            break

        send_choice(proc, idx)
        ok += 1
        if args.show:
            print(f"[{i}/{len(moves)}] {verb} {card}  (index {idx})")

        if args.sleep > 0:
            time.sleep(args.sleep)

        # Après avoir joué ce coup, on attend la prochaine liste d’options.
        next_opts, chunk = pump_until_options(reader, proc, hard_timeout=8.0, verbose=False)

        if args.show_state:
            # Affiche snapshot d’état basé sur le chunk (sortie entre ce coup et l’apparition des options suivantes)
            snap = extract_board_block(chunk, fallback_last_lines=args.state_lines)
            if snap:
                print(f"\n--- État après [{i}] {verb} {card} ---")
                print(snap)
                print("--- fin état ---\n")
            else:
                print(f"\n--- État après [{i}] {verb} {card} : (aucun texte d’état détecté) ---\n")

        if not next_opts:
            # Plus d’options -> probablement fin de partie
            break
        current_opts = next_opts

    # fermeture propre
    try:
        if proc.stdin: proc.stdin.close()
    except Exception: pass
    try:
        proc.terminate()
    except Exception: pass
    try:
        proc.wait(timeout=2)
    except Exception: pass

    print(f"\nReplay terminé : {ok}/{len(moves)} coups envoyés.")

if __name__ == "__main__":
    main()
