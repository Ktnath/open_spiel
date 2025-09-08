# -*- coding: utf-8 -*-
"""
build_il_dataset.py

Parcourt un dossier contenant des paires (init_XXXX.txt, solve_XXXX.txt/sole_XXXX.txt),
rejoue les coups standardisés via lonecli play, extrait les états (texte + hash),
et construit un dataset pour l'imitation learning en NPZ / NPY / Parquet.

Exemples:
  python build_il_dataset.py --lonecli path/to/lonecli.exe \
    --input_dir lb_il --out_fmt parquet --out_path dataset.parquet

  python build_il_dataset.py --lonecli .\\lonelybot\\target\\release\\deps\\lonecli.exe \
    --input_dir lb_il --out_fmt npz --out_path dataset.npz
"""

import argparse
import os
import re
import sys
import io
import json
import time
import glob
import subprocess
from typing import List, Tuple, Optional, Dict, Iterable

import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:
    pa = None
    pq = None


# ---------- Parsing solve ----------

STD_TOKEN_RE = re.compile(r'([0-9]|10|[AJQK])[♣♦♥♠]:[A-Za-z0-9]+▸[A-Za-z0-9♣♦♥♠]+')
# ex: "A♦:D▸♦", "2♦:1▸♦", "5♠:4▸2", "10♣:6▸♣", etc.

def parse_standard_tokens_from_solve(text: str) -> List[str]:
    """
    Tente d'extraire la ligne/bloc de coups standardisés depuis le fichier solve_*.
    Retourne la liste des tokens standard (ordre).
    """
    # stratégie: chercher tous les matches sur tout le texte, en respectant l’ordre.
    tokens = STD_TOKEN_RE.findall(text)
    # .findall() avec ce pattern renvoie seulement le 1er groupe si des parens ; on veut la string entière.
    # corrigeons: utilisons finditer et group(0).
    tokens = [m.group(0) for m in STD_TOKEN_RE.finditer(text)]
    return tokens


# ---------- Pairing files ----------

def enumerate_pairs(input_dir: str) -> List[Tuple[str, str, str]]:
    """
    Renvoie une liste [(key, init_path, solve_path)] triée par key (numéro).
    Cherche init_*.txt et solve_*.txt (ou sole_*.txt).
    """
    inits = sorted(glob.glob(os.path.join(input_dir, "init_*.txt")))
    pairs = []
    for init in inits:
        m = re.search(r'init_(\d+)\.txt$', os.path.basename(init))
        if not m:
            continue
        key = m.group(1)
        # solve ou sole
        candidates = [
            os.path.join(input_dir, f"solve_{key}.txt"),
            os.path.join(input_dir, f"sole_{key}.txt"),
            os.path.join(input_dir, f"sol_{key}.txt"),
        ]
        solve = None
        for c in candidates:
            if os.path.isfile(c):
                solve = c
                break
        if solve:
            pairs.append((key, init, solve))
    return pairs


# ---------- lonecli helpers ----------

def lonecli_supports_init_file(lonecli: str) -> bool:
    """
    Détecte si 'play' supporte une option pour injecter un init-file (heuristique via --help).
    """
    try:
        out = subprocess.run([lonecli, "play", "--help"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, check=False)
        help_txt = out.stdout or ""
        return ("--init" in help_txt) or ("--init-file" in help_txt) or ("--init_txt" in help_txt)
    except Exception:
        return False


def build_play_cmd(lonecli: str,
                   init_path: str,
                   seed_guess: Optional[int],
                   draw: int,
                   state_lines: int,
                   use_init_file: bool) -> List[str]:
    """
    Construit la commande 'play' avec --show_state pour que lonecli imprime l'état après chaque coup.
    On supporte deux modes:
      - use_init_file=True: on suppose une option init-file (nom vague: on tente différentes variantes)
      - sinon: on tente seed/draw (seed_guess = numéro issu du nom de fichier)
    """
    base = [lonecli, "play"]
    # drapeau(s) d’affichage
    base += ["--show_state", "--state_lines", str(state_lines), "--sleep", "0.0"]

    if use_init_file:
        # essaye plusieurs noms d’option; lonecli ignorera celles non reconnues
        # ordre: la plus probable d’abord
        base += ["--init-file", init_path, "--init", init_path, "--init_txt", init_path]
        # draw si nécessaire
        base += ["--draw", str(draw)]
        return base

    # fallback seed/draw
    if seed_guess is None:
        # dernier recours : 0
        seed_guess = 0
    base += ["--seed_type", "default", "--seed", str(seed_guess), "--draw", str(draw)]
    return base


def read_stream_lines(proc: subprocess.Popen) -> Iterable[str]:
    """
    Itère les lignes stdout d'un process en temps réel.
    """
    for line in iter(proc.stdout.readline, ''):
        if not line:
            break
        yield line


# ---------- Parsing play output ----------

HASH_RE = re.compile(r'^Hash:\s*(\S+)')
MOVE_HEADER_RE = re.compile(r'^Move:')

def consume_state_block(collected: List[str]) -> Tuple[str, str]:
    """
    Extrait (state_text, hash_str) d’un bloc collecté (lignes entre 2 états),
    en cherchant un 'Move:' et un 'Hash:'.
    state_text = texte complet du bloc 'Move:' jusqu’au 'Hash:' inclus.
    """
    if not collected:
        return ("", "")
    text = "".join(collected)
    # hash
    h = ""
    for ln in collected[::-1]:
        m = HASH_RE.search(ln)
        if m:
            h = m.group(1)
            break
    # si plusieurs 'Move:' on garde tout; l’important est d’avoir le hash
    return (text, h)


def run_replay_and_capture_states(lonecli_cmd: List[str],
                                  std_tokens: List[str],
                                  verbose_tag: str) -> Tuple[List[str], List[str]]:
    """
    Lance lonecli play (...), injecte les coups standardisés (un par ligne),
    récupère les états texte + hash après chaque coup.
    Retourne (states_text_after, hashes_after) de taille == len(std_tokens).

    Note: Pour limiter la complexité, on se contente des états "après" chaque coup.
    """
    proc = subprocess.Popen(
        lonecli_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    states_after = []
    hashes_after = []
    buffer_block = []
    seen_state_count = 0

    try:
        # lecture asynchrone pendant qu’on écrit les moves
        it_lines = read_stream_lines(proc)

        # On envoie les coups au fil de l’eau
        for i, tok in enumerate(std_tokens, 1):
            # injecte move
            if proc.stdin:
                proc.stdin.write(tok + "\n")
                proc.stdin.flush()
            # lire jusqu’à ce que lonecli imprime un nouveau bloc avec Hash:
            # on collecte les lignes jusqu’au prochain Hash
            # NB: si votre build n’imprime qu’un Hash par coup grâce à --show_state, ceci synchronise proprement
            block_lines = []
            while True:
                try:
                    ln = next(it_lines)
                except StopIteration:
                    # stdout épuisé
                    break
                block_lines.append(ln)
                # quand on voit un nouveau Hash, on détermine si c’est le hash post-coup
                if HASH_RE.search(ln):
                    # On boucle un peu plus pour inclure la dernière ligne " --- fin état --- " si votre build la met;
                    # sinon on s’arrête là.
                    # On "consomme" ce bloc comme un état complet.
                    stxt, hh = consume_state_block(block_lines)
                    states_after.append(stxt)
                    hashes_after.append(hh)
                    seen_state_count += 1
                    break
            # facultatif: afficher progression
            # print(f"[{verbose_tag}] captured state {seen_state_count}/{len(std_tokens)}", file=sys.stderr)

        # ferme stdin pour signaler la fin
        if proc.stdin:
            proc.stdin.close()

        # draine stdout restant (logs finaux)
        for ln in it_lines:
            pass

    finally:
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    if len(states_after) != len(std_tokens):
        print(f"[WARN] {verbose_tag}: états capturés {len(states_after)} != coups {len(std_tokens)}", file=sys.stderr)

    return states_after, hashes_after


# ---------- Dataset writers ----------

class ParquetStreamer:
    def __init__(self, out_path: str):
        if pq is None or pa is None:
            raise RuntimeError("pyarrow/pyarrow.parquet non disponibles. pip install pyarrow")
        self.out_path = out_path
        self.writer = None
        self.schema = None

    def write_rows(self, rows: List[Dict]):
        if not rows:
            return
        df = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df, preserve_index=False)
        if self.writer is None:
            self.schema = table.schema
            self.writer = pq.ParquetWriter(self.out_path, self.schema, compression="zstd")
        self.writer.write_table(table)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def save_npz(out_path: str, arr_dict: Dict[str, np.ndarray]):
    np.savez_compressed(out_path, **arr_dict)


def save_npy_pair(prefix: str, obs_list: List[str], moves_list: List[str], next_obs_list: List[str]):
    np.save(prefix + "_obs.npy", np.array(obs_list, dtype=object))
    np.save(prefix + "_moves.npy", np.array(moves_list, dtype=object))
    np.save(prefix + "_next_obs.npy", np.array(next_obs_list, dtype=object))


# ---------- Main pipeline ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lonecli", required=True, help="Chemin vers lonecli (exe/binaire).")
    ap.add_argument("--input_dir", required=True, help="Dossier contenant init_*.txt et solve_*.txt/sole_*.txt")
    ap.add_argument("--out_fmt", choices=["npz", "npy", "parquet"], required=True, help="Format de sortie")
    ap.add_argument("--out_path", required=True, help="Chemin du fichier de sortie (ou préfixe pour npy).")
    ap.add_argument("--draw", type=int, default=1, help="Draw (pile) si seed-mode requis.")
    ap.add_argument("--state_lines", type=int, default=50, help="Lignes d'état à demander à lonecli.")
    ap.add_argument("--max_games", type=int, default=0, help="Limite de parties (0 = toutes).")
    args = ap.parse_args()

    pairs = enumerate_pairs(args.input_dir)
    if not pairs:
        print("Aucune paire (init_*.txt + solve_*.txt/sole_*.txt) trouvée.", file=sys.stderr)
        sys.exit(1)

    supports_init = lonecli_supports_init_file(args.lonecli)
    print(f"[info] lonecli supports init-file: {supports_init}", file=sys.stderr)

    # sorties
    parquet_writer = None
    if args.out_fmt == "parquet":
        if pd is None or pq is None or pa is None:
            print("Parquet requis: pip install pandas pyarrow", file=sys.stderr)
            sys.exit(2)
        parquet_writer = ParquetStreamer(args.out_path)

    all_obs = []
    all_moves = []
    all_next_obs = []

    processed = 0

    for key, init_path, solve_path in pairs:
        if args.max_games and processed >= args.max_games:
            break

        # seed_guess depuis le nom
        try:
            seed_guess = int(key)
        except Exception:
            seed_guess = None

        with io.open(solve_path, "r", encoding="utf-8", errors="ignore") as f:
            solve_txt = f.read()

        std_tokens = parse_standard_tokens_from_solve(solve_txt)
        if not std_tokens:
            print(f"[WARN] {key}: aucun coup standardisé détecté dans {os.path.basename(solve_path)}. Skipping.", file=sys.stderr)
            continue

        # construit la commande play
        cmd = build_play_cmd(args.lonecli, init_path, seed_guess, args.draw, args.state_lines, supports_init)

        # rejoue et capture états
        states_after, hashes_after = run_replay_and_capture_states(cmd, std_tokens, verbose_tag=key)

        # si on n’a pas un état par coup, tronque à la taille minimale
        L = min(len(states_after), len(std_tokens))
        if L == 0:
            print(f"[WARN] {key}: aucun état capturé. Skipping.", file=sys.stderr)
            continue

        # On fabrique des lignes (obs, action, next_obs) :
        #  - On considère obs[i] = state_after[i-1], next_obs[i] = state_after[i]
        #  - Pour i=0, on met obs_init = état juste après un 'show' initial si lonecli l’imprime,
        #    sinon on met une chaîne vide. (Le replay classique imprime surtout l'état APRES coup;
        #    on aura donc obs vide pour la première transition.)
        obs_list = [""]
        obs_list += states_after[:-1]
        next_list = states_after
        moves_list = std_tokens[:L]

        if args.out_fmt == "parquet":
            rows = []
            for i in range(L):
                rows.append({
                    "game_id": int(key),
                    "step": i + 1,
                    "move_std": moves_list[i],
                    "obs_text": obs_list[i],
                    "next_text": next_list[i],
                    "obs_hash": "" if i >= len(hashes_after) else (hashes_after[i-1] if i > 0 else ""),
                    "next_hash": hashes_after[i] if i < len(hashes_after) else "",
                    "init_file": os.path.basename(init_path),
                    "solve_file": os.path.basename(solve_path),
                })
            parquet_writer.write_rows(rows)

        elif args.out_fmt == "npz":
            all_obs.extend(obs_list)
            all_moves.extend(moves_list)
            all_next_obs.extend(next_list)

        else:  # npy
            all_obs.extend(obs_list)
            all_moves.extend(moves_list)
            all_next_obs.extend(next_list)

        processed += 1
        print(f"[ok] {key}: {L} transitions", file=sys.stderr)

    # finalize outputs
    if args.out_fmt == "parquet" and parquet_writer:
        parquet_writer.close()
        print(f"[done] Parquet écrit → {args.out_path}")

    elif args.out_fmt == "npz":
        save_npz(args.out_path, {
            "obs_text": np.array(all_obs, dtype=object),
            "move_std": np.array(all_moves, dtype=object),
            "next_text": np.array(all_next_obs, dtype=object),
        })
        print(f"[done] NPZ écrit → {args.out_path}")

    else:  # npy
        prefix = args.out_path
        save_npy_pair(prefix, all_obs, all_moves, all_next_obs)
        print(f"[done] NPY écrits → {prefix}_obs.npy, {prefix}_moves.npy, {prefix}_next_obs.npy")


if __name__ == "__main__":
    main()
