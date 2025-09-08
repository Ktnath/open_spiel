# postclean_v3.py
import argparse, re, numpy as np, pandas as pd

def first_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def build_label(df: pd.DataFrame) -> pd.Series:
    # 1) colonnes prêtes
    ready = first_col(df, [
        "label","std_label","action_label","std_move","move_std","move_label","plan_label",
        "std","move","action","std_text","std_str"
    ])
    lab = df[ready].astype(str).str.strip() if ready else pd.Series([""]*len(df), index=df.index)

    # 2) (kind + card) si dispo
    kind = first_col(df, ["std_kind","kind","move_kind","action_kind","type","std_code"])
    card = first_col(df, ["std_card","card","move_card","action_card","card_str"])
    if kind and card and lab.eq("").any():
        need = lab.eq("")
        lab.loc[need] = (df[kind].astype(str).str.strip() + " " +
                         df[card].astype(str).str.strip()).loc[need].str.strip()

    # 3) fallback sur 'move'
    if 'move' in df.columns:
        lab = lab.mask(lab.eq(""), df['move'].astype(str).str.strip())

    return lab.fillna("")

DROP_FULL_LINE_PATTERNS = (
    r'^Move:\b',                      # entêtes Move:
    r'^Hash:\b',                      # entêtes Hash:
    r'^Already existed state\b',      # message duplicat
    r'^\s*Move:\s*Invalid move\b',    # invalid move line
    r'^\s*\d+\.[A-Z]{1,3}\b',         # "0.PS 2♦," "1.R 7♠," etc.
)

drop_re = re.compile("|".join(DROP_FULL_LINE_PATTERNS))

def extract_board(s: str) -> str:
    """Conserve l'ASCII du plateau en retirant les lignes parasites."""
    if not isinstance(s, str) or not s:
        return ""
    s = s.replace('\r\n','\n').replace('\r','\n')
    kept = []
    for ln in s.splitlines():
        # enlève les caractères invisibles fréquents
        l = ln.replace('\t', '    ').rstrip()
        if not l: 
            continue
        if drop_re.match(l):
            continue
        kept.append(l)
    out = "\n".join(kept).strip()
    # si après nettoyage il ne reste que du bruit minuscule, considère vide
    if len(out) < 8:
        return ""
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Parquet brut: il_auto.parquet")
    ap.add_argument("--out_parquet", default="il_auto_clean3.parquet")
    ap.add_argument("--out_npz", default="il_auto_clean3.npz")
    ap.add_argument("--min_chars", type=int, default=8, help="Longueur min pour garder state_before")
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)

    # Harmonise quelques noms si besoin
    if "step" in df.columns and "step_idx" not in df.columns:
        df = df.rename(columns={"step":"step_idx"})
    if "state_before_ascii" in df.columns and "state_before" not in df.columns:
        df = df.rename(columns={"state_before_ascii":"state_before"})
    if "state_after_ascii" in df.columns and "state_after" not in df.columns:
        df = df.rename(columns={"state_after_ascii":"state_after"})

    # Extrait plateau
    for col in ["state_before","state_after"]:
        if col in df.columns:
            df[col] = df[col].apply(extract_board)
        else:
            df[col] = ""

    # Reconstruit label si manquant/vide
    if ("label" not in df.columns) or df["label"].astype(str).str.strip().eq("").all():
        df["label"] = build_label(df)

    n0 = len(df)
    nbefore_empty = (df["state_before"].astype(str).str.len() == 0).sum()
    nafter_empty  = (df["state_after"].astype(str).str.len() == 0).sum()
    print(f"Avant filtre: {n0} | state_before vides: {nbefore_empty} | state_after vides: {nafter_empty}")

    # Filtre: garder si state_before non vide + label non vide
    keep = (df["state_before"].astype(str).str.len() >= args.min_chars) & \
           (df["label"].astype(str).str.len() > 0)
    dropped = (~keep).sum()
    df = df[keep].reset_index(drop=True)
    print(f"Lignes supprimées: {dropped} | gardées: {len(df)}")

    # Encodage actions
    df["act_id"], act_vocab = pd.factorize(df["label"].astype(str).str.strip())
    print(f"Nb d'actions distinctes: {len(act_vocab)}")

    # Sauvegardes
    df.to_parquet(args.out_parquet, index=False)
    print(f"Écrit Parquet -> {args.out_parquet}")

    np.savez_compressed(
        args.out_npz,
        state_before=df["state_before"].astype(str).values,
        state_after=df["state_after"].astype(str).values,
        label=df["label"].astype(str).values,
        act_id=df["act_id"].astype(np.int32).values,
        seed=(df["seed"].astype(np.int32).values if "seed" in df.columns else np.zeros(len(df), np.int32)),
        step_idx=(df["step_idx"].astype(np.int32).values if "step_idx" in df.columns else np.arange(len(df), dtype=np.int32)),
        action_vocab=np.array(act_vocab, dtype=object),
    )
    print(f"Écrit NPZ -> {args.out_npz}")

if __name__ == "__main__":
    main()
