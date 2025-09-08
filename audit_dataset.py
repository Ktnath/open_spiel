#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse, re, sys, json
from pathlib import Path
import pandas as pd
import numpy as np

# -------- Helpers texte --------
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RE_FACEDOWN = re.compile(r"\*\*")
RE_MOJIBAKE = re.compile(r"â™.")  # ex: â™¥ â™  â™¦ â™£
SUITS = "♠♥♦♣"

def to_str(x):
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    return str(x)

def has_suits(s):
    s = to_str(s)
    return any(ch in s for ch in SUITS)

def has_mojibake(s):
    s = to_str(s)
    return RE_MOJIBAKE.search(s) is not None

def count_facedown(s):
    return len(RE_FACEDOWN.findall(to_str(s)))

def norm_state(s):
    s = to_str(s)
    s = ANSI_RE.sub("", s)
    # on garde * et les enseignes; on normalise juste les fins de ligne
    lines = s.splitlines()
    lines = [ln.rstrip() for ln in lines]
    return "\n".join(lines).strip("\n")

def parse_args():
    ap = argparse.ArgumentParser(description="Audit d’un dataset IL solitaire (parquet + dump optionnel).")
    ap.add_argument("--parquet", "--in", dest="parquet", required=True, help="Chemin du parquet IL (ex: il_auto.parquet)")
    ap.add_argument("--dump", help="Optionnel: play_stdio_dump.txt pour croiser les stats")
    ap.add_argument("--out_anomalies", help="Optionnel: écrit un parquet des lignes anormales")
    ap.add_argument("--out_report", help="Optionnel: écrit un rapport JSON synthèse")
    return ap.parse_args()

def main():
    args = parse_args()
    p = Path(args.parquet)
    if not p.exists():
        print(f"[ERREUR] Parquet introuvable: {p}", file=sys.stderr)
        sys.exit(2)

    df = pd.read_parquet(p)
    print(f"Chargé: {len(df)} lignes depuis {p}")
    print("Colonnes:", list(df.columns))

    # Colonnes attendues (avec fallback souple)
    def pick(name_opts):
        for n in name_opts:
            if n in df.columns: return n
        return None

    col_seed   = pick(["seed"])
    col_step   = pick(["step_idx","step","t"])
    col_move   = pick(["move","label","std_label","action"])
    col_sb     = pick(["state_before","before","s_before","state_b"])
    col_hb     = pick(["hash_before","h_before","hash_b"])
    col_sa     = pick(["state_after","after","s_after","state_a"])
    col_ha     = pick(["hash_after","h_after","hash_a"])

    required = [col_seed, col_step, col_move, col_sb, col_sa]
    if any(c is None for c in required):
        print("[ERREUR] Colonnes essentielles manquantes.", file=sys.stderr)
        for nm, val in [("seed",col_seed),("step_idx",col_step),("move",col_move),("state_before",col_sb),("state_after",col_sa)]:
            print(f"  - {nm}: {val}", file=sys.stderr)
        sys.exit(2)

    # Normalisation légère
    for c in [col_sb, col_sa]:
        df[c] = df[c].map(norm_state)

    # 1) Présence des '**' (cartes cachées) dans before/after
    sb_fd = df[col_sb].map(count_facedown)
    sa_fd = df[col_sa].map(count_facedown)
    n_sb_fd = (sb_fd > 0).sum()
    n_sa_fd = (sa_fd > 0).sum()
    print(f"États avec '**' — before: {n_sb_fd} | after: {n_sa_fd} | seeds: {df[col_seed].nunique()}")

    # 2) Invalid move / Already existed state injectés dans l’état
    has_invalid_sb = df[col_sb].str.contains("Invalid move", regex=False).sum()
    has_invalid_sa = df[col_sa].str.contains("Invalid move", regex=False).sum()
    has_dup_sb = df[col_sb].str.contains("Already existed state", regex=False).sum()
    has_dup_sa = df[col_sa].str.contains("Already existed state", regex=False).sum()
    print(f"Occurrences 'Invalid move' — before: {has_invalid_sb} | after: {has_invalid_sa}")
    print(f"Occurrences 'Already existed state' — before: {has_dup_sb} | after: {has_dup_sa}")

    # 3) États identiques (no-op inattendus)
    same_state = (df[col_sb] == df[col_sa])
    nb_same = int(same_state.sum())
    print(f"États identiques before==after: {nb_same}  ({100.0*nb_same/len(df):.2f}%)")

    # 4) Enseignes: présentes ou mojibake ?
    suits_sb = df[col_sb].map(has_suits).sum()
    suits_sa = df[col_sa].map(has_suits).sum()
    mojibake_sb = df[col_sb].map(has_mojibake).sum()
    mojibake_sa = df[col_sa].map(has_mojibake).sum()
    print(f"Présence d’enseignes (♠♥♦♣) — before: {suits_sb} | after: {suits_sa}")
    print(f"Mojibake (â™.) — before: {mojibake_sb} | after: {mojibake_sa}")

    # 5) Intégrité des hash (after[i] == before[i+1]) si colonnes hash dispos
    link_ok = None
    broken = []
    if col_hb and col_ha:
        # numériser
        hb = pd.to_numeric(df[col_hb], errors="coerce")
        ha = pd.to_numeric(df[col_ha], errors="coerce")
        df["_hb"] = hb
        df["_ha"] = ha
        ok_count = 0
        total_links = 0

        for seed, g in df.groupby(col_seed, sort=True):
            g = g.sort_values(col_step)
            hb_next = g["_hb"].shift(-1)
            same = (g["_ha"] == hb_next)
            # la dernière transition n’a pas de “next before”
            same = same.iloc[:-1]
            ok_count += int(same.sum())
            total_links += len(same)
            if (~same).any():
                bad_idx = g.index[:-1][~same]
                for ix in bad_idx:
                    broken.append(int(ix))

        link_ok = 100.0 * ok_count / max(1, total_links)
        print(f"Liens hash (after -> next before) OK: {link_ok:.4f}% | cassés: {len(broken)} / {total_links}")
    else:
        print("Colonnes hash_* absentes — saut du test d’intégrité de liens.")

    # 6) Détection de la “phase ouverte” (plus aucune ** dans le tableau)
    #    -> on trouve pour chaque seed la première position où sb_fd == 0 ET (ensuite jamais >0)
    #    -> utile pour mesurer combien de transitions post-flip subsistent
    post_open_rows = 0
    seeds_with_post = 0
    per_seed_stats = []

    for seed, g in df.groupby(col_seed, sort=True):
        g = g.sort_values(col_step)
        fd_any = (g[col_sb].map(count_facedown) > 0)
        if not fd_any.any():
            # jamais de '**' vus — probablement nettoyage trop agressif à la génération ou seed très tardive
            per_seed_stats.append((seed, 0, len(g), 0))
            continue
        # première position depuis laquelle on ne revoit plus de FD
        # on regarde le suffixe max tel que toutes les values == False
        idx = None
        values = fd_any.values
        for i in range(len(values)):
            if not values[i] and (not values[i+1:].any()):
                idx = i
                break
        if idx is not None:
            post = len(g) - (idx + 1)
            post_open_rows += post
            seeds_with_post += 1
            per_seed_stats.append((seed, idx, len(g), post))
        else:
            per_seed_stats.append((seed, -1, len(g), 0))

    if len(per_seed_stats) > 0:
        post_total = int(post_open_rows)
        print(f"Seeds avec phase post-flip détectée: {seeds_with_post}/{df[col_seed].nunique()} | lignes post-flip totales: {post_total}")

    # 7) Top actions
    if col_move:
        top = df[col_move].value_counts().head(20)
        print("Top actions:\n", top)

    # 8) Récap anomalies & échantillons
    anomalies_idx = set()
    # a) Invalid/Already existed in states
    anomalies_idx.update(df.index[df[col_sb].str.contains("Invalid move|Already existed state", regex=True)])
    anomalies_idx.update(df.index[df[col_sa].str.contains("Invalid move|Already existed state", regex=True)])
    # b) same before/after
    anomalies_idx.update(df.index[same_state])
    # c) mojibake repéré
    anomalies_idx.update(df.index[df[col_sb].map(has_mojibake)])
    anomalies_idx.update(df.index[df[col_sa].map(has_mojibake)])
    # d) hash broken
    if broken:
        anomalies_idx.update(broken)

    anomalies_idx = sorted(anomalies_idx)
    print(f"Anomalies détectées (index uniques): {len(anomalies_idx)}")

    if anomalies_idx:
        sample = df.loc[anomalies_idx[:10], [col_seed,col_step,col_move,col_sb,col_sa] + ([col_hb,col_ha] if col_hb and col_ha else [])]
        print("\n--- ÉCHANTILLON anomalies (10 max) ---")
        with pd.option_context("display.max_colwidth", 200):
            print(sample.to_string(index=True))
        print("--- fin échantillon ---")

    if args.out_anomalies and anomalies_idx:
        outp = Path(args.out_anomalies)
        df.loc[anomalies_idx].to_parquet(outp, index=False)
        print(f"Écrit parquet anomalies -> {outp}")

    # 9) Audit du dump brut (si fourni)
    report = {
        "rows": int(len(df)),
        "states_with_fd": {"before": int(n_sb_fd), "after": int(n_sa_fd)},
        "invalid_tokens": {"before": int(has_invalid_sb), "after": int(has_invalid_sa)},
        "dup_tokens": {"before": int(has_dup_sb), "after": int(has_dup_sa)},
        "same_state": int(nb_same),
        "suits_present": {"before": int(suits_sb), "after": int(suits_sa)},
        "mojibake": {"before": int(mojibake_sb), "after": int(mojibake_sa)},
        "hash_link_ok_pct": float(link_ok) if link_ok is not None else None,
        "hash_broken_count": int(len(broken)) if link_ok is not None else None,
        "seeds": int(df[col_seed].nunique()),
        "postflip": {"seeds_with_post": int(seeds_with_post), "rows_post_total": int(post_open_rows)},
        "top_actions": df[col_move].value_counts().head(50).to_dict() if col_move else {},
    }

    if args.dump:
        dump_p = Path(args.dump)
        if dump_p.exists():
            txt = dump_p.read_text(errors="ignore")
            lines = txt.count("\n")
            n_move = txt.count("Move:")
            n_hash = txt.count("Hash:")
            n_invalid = txt.count("Invalid move")
            n_dup = txt.count("Already existed state")
            n_moji = len(RE_MOJIBAKE.findall(txt))
            report["dump"] = {
                "path": str(dump_p),
                "lines": lines,
                "count_Move": n_move,
                "count_Hash": n_hash,
                "count_Invalid": n_invalid,
                "count_AlreadyExisted": n_dup,
                "mojibake_count": n_moji,
            }
            print("\n--- Résumé dump ---")
            for k,v in report["dump"].items():
                print(f"{k}: {v}")
        else:
            print(f"[WARN] Dump introuvable: {dump_p}")

    if args.out_report:
        rp = Path(args.out_report)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Écrit rapport JSON -> {rp}")

if __name__ == "__main__":
    main()
