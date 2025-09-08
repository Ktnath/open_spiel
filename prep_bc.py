#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prep_bc.py — préparation du dataset pour BC (behaviour cloning)

Correctifs inclus :
- Détection fiable des cartes cachées : simple recherche de "**" (sans \b).
- Troncature "post-flip" : on garde jusqu'au DERNIER coup dont state_before contient au moins un "**".
- Résumés clairs + garde-fous si le filtre viderait tout.

Usage typique :
    python prep_bc.py --in .\il_auto.parquet --out .\il_auto_trainval.parquet --trim_after_open

Options utiles :
    --trim_after_open    Coupe toutes les transitions après l’ouverture complète du tableau.
    --seed_split 0.9     Partage train/val par seeds (par défaut 0.9).
"""

import argparse
import sys
import re
from typing import Tuple

import numpy as np
import pandas as pd


def contains_hidden(s: str) -> bool:
    """Retourne True si l'état ASCII contient des cartes cachées."""
    if not isinstance(s, str):
        return False
    # Variantes possibles par prudence (ASCII *, astrisk unicode peu probables, mais safe)
    return ("**" in s) or ("﹡﹡" in s) or ("＊＊" in s)


def trim_postflip(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Pour chaque seed, on supprime toutes les lignes STRICTEMENT après la dernière
    occurrence où state_before contenait des cartes cachées (**).

    On conserve donc :
      - tous les coups jusqu'au dernier 'hidden == True' (inclus),
      - rien après (post-flip).
    """
    removed = 0
    kept = 0
    seeds_with_flip = 0
    out_parts = []

    # Assure l'ordre par seed/step
    df = df.sort_values(["seed", "step_idx"]).reset_index(drop=True)

    for seed, g in df.groupby("seed", sort=False):
        gb = g.copy()
        hidden = gb["state_before"].astype(str).apply(contains_hidden)

        if hidden.any():
            seeds_with_flip += 1
            last_keep_pos = hidden[hidden].index[-1]
            # On garde TOUT jusqu’au dernier état avec ** (inclus)
            kept_block = gb.loc[gb.index.min(): last_keep_pos]
        else:
            # Aucun ** jamais vu pour ce seed -> on garde tout (pas de tronquage)
            kept_block = gb

        out_parts.append(kept_block)
        kept += len(kept_block)
        removed += (len(gb) - len(kept_block))

    out = pd.concat(out_parts, axis=0, ignore_index=True)
    stats = dict(
        seeds_total=df["seed"].nunique(),
        seeds_with_postflip=seeds_with_flip,
        removed=removed,
        kept=kept,
    )
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="./il_auto.parquet",
                    help="Parquet d’entrée (transitions brutes)")
    ap.add_argument("--out", dest="out_path", default="./il_auto_trainval.parquet",
                    help="Parquet de sortie filtré")
    ap.add_argument("--trim_after_open", action="store_true",
                    help="Couper toutes les transitions après ouverture complète du tableau (plus de '**').")
    ap.add_argument("--seed_split", type=float, default=0.9,
                    help="Ratio de seeds pour l’ensemble train (reste en val). Défaut 0.9.")
    args = ap.parse_args()

    # Chargement
    df = pd.read_parquet(args.in_path)
    print(f"Chargé: {len(df)} lignes depuis {args.in_path}")
    print("Colonnes:", list(df.columns))

    # Normalise colonnes clés
    needed = ["seed", "step_idx", "move", "state_before", "state_after", "hash_before", "hash_after"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"[ERREUR] Colonnes manquantes: {missing}")
        sys.exit(1)

    # Sanity: combien d'états ont encore des '**' ?
    has_hidden_before = df["state_before"].astype(str).str.contains(r"\*\*").sum()
    has_hidden_after  = df["state_after"].astype(str).str.contains(r"\*\*").sum()
    seeds = df["seed"].nunique()
    print(f"États avec '**' — before: {has_hidden_before} | after: {has_hidden_after} | seeds: {seeds}")

    # Option de troncature post-flip
    if args.trim_after_open:
        trimmed, st = trim_postflip(df)
        print(f"Seeds avec phase post-flip détectée: {st['seeds_with_postflip']}/{st['seeds_total']} "
              f"({st['seeds_with_postflip']/max(1,st['seeds_total']):.1%})")
        print(f"Troncature après ouverture: {st['removed']} lignes supprimées")
        df = trimmed

        if len(df) == 0:
            print("[ALERTE] Après troncature, il ne reste plus aucune ligne.")
            # Quelques indices de debug :
            sample = pd.read_parquet(args.in_path, columns=["seed", "step_idx", "state_before"]).head(5)
            print("Extrait (états bruts) :")
            with pd.option_context("display.max_colwidth", 120):
                print(sample)
            print("→ Vérifie que les états contiennent bien des '**'. "
                  "S’ils ont été nettoyés (ou format modifié), adapte la détection dans contains_hidden().")
            # On sort quand même un fichier vide pour signaler en pipeline
            df.to_parquet(args.out_path, index=False)
            print(f"Écrit -> {args.out_path}")
            return

    # (Optionnel) split train/val par seeds (on emballe tout ensemble pour l’instant)
    # Le split exact sera souvent géré au loader/entraîneur, mais on garde l’info ici.
    seed_list = df["seed"].unique()
    split_idx = int(args.seed_split * len(seed_list))
    train_seeds = set(seed_list[:split_idx])
    df["split"] = np.where(df["seed"].isin(train_seeds), "train", "val")

    # Stats actions
    print(f"Après filtres: {len(df)} lignes")
    if len(df):
        top = df["move"].value_counts().head(20)
        print("Top actions:")
        with pd.option_context("display.max_rows", 20):
            print(top)

    # Sauvegarde
    df.to_parquet(args.out_path, index=False)
    print(f"Écrit -> {args.out_path}")


if __name__ == "__main__":
    main()
