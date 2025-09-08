#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, re, sys
import pandas as pd

NOISE_PATTERNS = (
    r'^Move:.*$',               # ligne "Move: ..."
    r'^Already existed state$', # doublon
    r'^Hash:.*$',               # hash
    r'^\+.*$',                  # suggestions "+0 ..."
    r'^>.*$',                   # variantes ">"
    r'^Move: Invalid move.*$',  # cas particulier
)
_noise_re = re.compile("|".join(NOISE_PATTERNS), re.M)

def strip_noise(block: str) -> str:
    """Supprime le bruit des dumps d'état lonecli."""
    if not isinstance(block, str):
        return block
    cleaned = _noise_re.sub("", block)
    # supprime les lignes "0.DS A♠," etc. (pas la ligne d’entête des colonnes "1. 2. 3. 4.")
    cleaned = re.sub(r'^\s*\d+\.[A-Z].*$', "", cleaned, flags=re.M)
    # compacte les lignes vides
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()
    return cleaned

def build_label_if_missing(df: pd.DataFrame) -> pd.Series:
    """
    Crée un champ 'label' si absent :
      - si 'label' existe déjà => le normalise
      - sinon si 'move' existe => nettoie 'move' pour enlever les suffixes "(index ...)" etc.
      - sinon renvoie une série vide
    """
    if "label" in df.columns:
        lab = df["label"].astype(str)
    elif "move" in df.columns:
        lab = df["move"].astype(str)
    else:
        return pd.Series([""] * len(df), index=df.index, dtype="string")

    # Enlève " (index n)" et espaces multiples
    lab = lab.str.replace(r'\s*\(index\s*\d+\)\s*$', "", regex=True)
    lab = lab.str.replace(r'\s+', " ", regex=True).str.strip()
    return lab

def main():
    ap = argparse.ArgumentParser(
        description="Nettoie les états lonecli dans un parquet (et ajoute 'label' si besoin)."
    )
    ap.add_argument("--in",  dest="in_path",  required=True, help="Parquet source (ex: il_auto.parquet)")
    ap.add_argument("--out", dest="out_path", required=True, help="Parquet de sortie nettoyé")
    ap.add_argument("--preview", action="store_true", help="Affiche un aperçu avant/après")
    args = ap.parse_args()

    df = pd.read_parquet(args.in_path)
    if "state_before" not in df.columns or "state_after" not in df.columns:
        print("Colonnes requises manquantes: 'state_before' et 'state_after'.", file=sys.stderr)
        print("Colonnes présentes:", list(df.columns), file=sys.stderr)
        sys.exit(2)

    # Nettoyage des blocs d’état
    df["state_before"] = df["state_before"].apply(strip_noise)
    df["state_after"]  = df["state_after"].apply(strip_noise)

    # Ajout / normalisation du label
    df["label"] = build_label_if_missing(df)

    # Réordonne (si présentes)
    cols = ["seed","step_idx","label","move","state_before","state_after","hash_before","hash_after"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]

    if args.preview:
        print("Aperçu:")
        print(df.head(3))

    # Sauvegarde
    df.to_parquet(args.out_path, index=False)
    print(f"OK: écrit {len(df):,} lignes -> {args.out_path}")

if __name__ == "__main__":
    main()
