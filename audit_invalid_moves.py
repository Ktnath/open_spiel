# audit_invalid_moves.py  — version corrigée
import re, argparse, pathlib
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict
import pandas as pd

# === RegEx de base ===
MOVE_MENU_RE    = re.compile(r'^Move:\s*(.+)$')           # "Move: +0 3♦ +1 5♥ ..."
MOVE_INVALID_RE = re.compile(r'^Move:\s*Invalid move')    # "Move: Invalid move"
HASH_RE         = re.compile(r'^Hash:\s*(\d+)')
ALREADY_RE      = re.compile(r'^Already existed state')
SEED_RE         = re.compile(r'^=== Seed (\d+)')
STEP_RE         = re.compile(r'^\[(\d+)/(\d+)\]')

# Items dans la ligne de menu: "+0 3♦", ">1 Q♣", ...
MENU_ITEM_RE    = re.compile(r'([+>])(\d+)\s+([^\s,]+)')

def has_menu_items(text: str) -> bool:
    return MENU_ITEM_RE.search(text) is not None

@dataclass
class Event:
    seed: Optional[int]
    step_idx: Optional[int]
    pre_hash: Optional[int]
    post_hash: Optional[int]
    invalid_move: bool
    already_existed: bool
    menu_before: str
    menu_after: str
    status: str   # APPLIED | DUP_NOOP | AUTO_DRIFT | STALE_MENU | ENGINE_REJECT

def classify(invalid: bool, already: bool, pre_h: Optional[int], post_h: Optional[int]) -> str:
    if not invalid:
        return "APPLIED"
    if already and pre_h is not None and post_h is not None and pre_h == post_h:
        return "DUP_NOOP"
    if pre_h is not None and post_h is not None and pre_h != post_h:
        return "AUTO_DRIFT"
    if not already and pre_h is not None and post_h is not None and pre_h == post_h:
        return "STALE_MENU"
    return "ENGINE_REJECT"

def audit_dump(path: pathlib.Path) -> pd.DataFrame:
    # On lit en mémoire (ça va sur ~quelques millions de lignes)
    with path.open('r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    N = len(lines)
    i = 0

    events: List[Event] = []
    last_hash: Optional[int] = None
    last_real_menu: str = ""   # dernier "Move:" contenant des items +0/+1/... (pas "Invalid move")
    current_seed: Optional[int] = None
    current_step: Optional[int] = None

    while i < N:
        line = lines[i].rstrip('\n')

        # Meta (facultatif)
        m = SEED_RE.search(line)
        if m:
            try: current_seed = int(m.group(1))
            except: pass

        m = STEP_RE.search(line)
        if m:
            try: current_step = int(m.group(1))
            except: pass

        m = HASH_RE.match(line)
        if m:
            try: last_hash = int(m.group(1))
            except: pass
            i += 1
            continue

        # *** IMPORTANT: tester "Invalid move" AVANT le menu générique ***
        if MOVE_INVALID_RE.match(line):
            # Événement d'échec associé au dernier vrai menu connu ET au hash courant
            pre_h = last_hash
            already = False
            post_h = None
            next_menu = ""

            # On scanne vers l'avant jusqu'au prochain Hash, et si possible le menu suivant
            j = i + 1
            while j < N:
                s = lines[j].rstrip('\n')
                if ALREADY_RE.match(s):
                    already = True
                mh = HASH_RE.match(s)
                if mh:
                    try: post_h = int(mh.group(1))
                    except: pass
                    # on peut tenter de capturer le prochain "vrai" menu après ce hash
                    k = j + 1
                    while k < N:
                        s2 = lines[k].rstrip('\n')
                        if MOVE_MENU_RE.match(s2) and not MOVE_INVALID_RE.match(s2):
                            content = MOVE_MENU_RE.match(s2).group(1)
                            if has_menu_items(content):
                                next_menu = content
                                break
                        # ne pas scroller indéfiniment
                        if HASH_RE.match(s2):
                            break
                        k += 1
                    break
                j += 1

            status = classify(True, already, pre_h, post_h)
            events.append(Event(
                seed=current_seed,
                step_idx=current_step,
                pre_hash=pre_h,
                post_hash=post_h,
                invalid_move=True,
                already_existed=already,
                menu_before=last_real_menu,
                menu_after=next_menu,
                status=status
            ))
            i = j if post_h is not None else i + 1
            continue

        # Lignes "Move: ..." normales (menus avec items)
        mm = MOVE_MENU_RE.match(line)
        if mm:
            content = mm.group(1)
            # Ne mémoriser comme "vrai menu" que s'il y a des items
            if has_menu_items(content):
                last_real_menu = content

                # Chercher si, avant le prochain Hash, on voit un "Invalid move"
                saw_invalid = False
                saw_already = False
                next_hash = None

                j = i + 1
                while j < N:
                    s = lines[j].rstrip('\n')
                    if MOVE_INVALID_RE.match(s):
                        saw_invalid = True
                    if ALREADY_RE.match(s):
                        saw_already = True
                    mh = HASH_RE.match(s)
                    if mh:
                        try: next_hash = int(mh.group(1))
                        except: pass
                        break
                    j += 1

                status = classify(saw_invalid, saw_already, last_hash, next_hash)
                # Note: cet "événement menu" représente l'état juste AVANT la commande.
                # On loggue quand même: utile pour connaître les fenêtres sans invalid.
                events.append(Event(
                    seed=current_seed,
                    step_idx=current_step,
                    pre_hash=last_hash,
                    post_hash=next_hash,
                    invalid_move=saw_invalid,
                    already_existed=saw_already,
                    menu_before=content,
                    menu_after="",
                    status=status
                ))
                i = j if next_hash is not None else i + 1
                continue

        i += 1

    return pd.DataFrame([asdict(e) for e in events])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="play_stdio_dump.txt")
    ap.add_argument("--out_parquet", default=None)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    df = audit_dump(pathlib.Path(args.dump))
    if df.empty:
        print("Aucun événement détecté.")
        return

    print("Total événements:", len(df))
    print("\nPar statut:\n", df['status'].value_counts(dropna=False))
    print("\nInvalid move rate:", round(100.0 * df['invalid_move'].mean(), 2), "%")

    if args.out_parquet:
        df.to_parquet(args.out_parquet, index=False)
        print("\nÉcrit:", args.out_parquet)
    if args.out_csv:
        df.to_csv(args.out_csv, index=False)
        print("Écrit:", args.out_csv)

if __name__ == "__main__":
    main()
