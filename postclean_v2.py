# postclean_v2.py
import argparse, re, numpy as np, pandas as pd

def normalize_ascii(x):
    if not isinstance(x, str): return x
    s = x.replace('\r\n', '\n').replace('\r', '\n')
    s = s.replace('\t', '    ')
    s = re.sub(r'[ \t]+\n', '\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    s = s.strip()
    # si c'est juste des en-têtes "Move:", "Hash:", on considère vide
    if re.fullmatch(r'(Move:.*|Hash:.*|Already existed state|Move: Invalid move)+', s, flags=re.S):
        return ""
    return s

def first_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def build_label(df):
    # 1) colonnes prêtes
    ready = first_col(df, [
        "label","std_label","action_label","std_move","move_std","move_label","plan_label",
        "std","move","action","std_text","std_str"
    ])
    if ready is not None:
        lab = df[ready].astype(str).str.strip()
        # s'il y a vraiment du vide, on essaiera plus bas
    else:
        lab = pd.Series([""]*len(df), index=df.index)

    # 2) (kind + card) si dispo
    kind = first_col(df, ["std_kind","kind","move_kind","action_kind","type","std_code"])
    card = first_col(df, ["std_card","card","move_card","action_card","card_str"])
    if kind and card and (lab.eq("").any()):
        need = lab.eq("")
        k = df[kind].astype(str).str.strip()
        c = df[card].astype(str).str.strip()
        lab.loc[need] = (k + " " + c).loc[need].str.strip()

    # 3) fallback sur 'move' si présent
    if 'move' in df.columns:
        m = df['move'].astype(str).str.strip()
        lab = lab.mask(lab.eq(""), m)

    return lab.fillna("")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Parquet d'entrée (ex: il_auto.parquet ou il_auto_clean.parquet)")
    ap.add_argument("--out_parquet", default="il_auto_clean2.parquet")
    ap.add_argument("--out_npz", default="il_auto_clean2.npz")
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)
    # Standardise noms si besoin
    if "step" in df.columns and "step_idx" not in df.columns:
        df = df.rename(columns={"step":"step_idx"})
    if "state_before_ascii" in df.columns and "state_before" not in df.columns:
        df = df.rename(columns={"state_before_ascii":"state_before"})
    if "state_after_ascii" in df.columns and "state_after" not in df.columns:
        df = df.rename(columns={"state_after_ascii":"state_after"})

    # Normalisation légère
    for col in ["state_before","state_after"]:
        if col in df.columns:
            df[col] = df[col].apply(normalize_ascii)
        else:
            df[col] = ""

    # Reconstruit label si nécessaire
    if "label" not in df.columns or df["label"].isna().all() or (df["label"].astype(str).str.strip()=="").all():
        df["label"] = build_label(df)

    # Compteurs avant filtre
    n0 = len(df)
    nbefore_empty = (df["state_before"].astype(str).str.len()==0).sum()
    nafter_empty  = (df["state_after"].astype(str).str.len()==0).sum()
    print(f"Avant filtre: {n0} lignes | state_before vides: {nbefore_empty} | state_after vides: {nafter_empty}")

    # 🔧 Nouveau filtre: on garde si state_before non vide ET label non vide
    keep = (df["state_before"].astype(str).str.len() > 0) & (df["label"].astype(str).str.len() > 0)
    dropped = (~keep).sum()
    df = df[keep].reset_index(drop=True)
    print(f"Lignes supprimées: {dropped}  | Lignes gardées: {len(df)}")

    # Encodage action
    df["label"] = df["label"].astype(str).str.strip()
    df["act_id"], act_vocab = pd.factorize(df["label"])
    print(f"Nb d'actions distinctes: {len(act_vocab)}")

    # Sauvegarde Parquet
    df.to_parquet(args.out_parquet, index=False)
    print(f"Écrit Parquet filtré -> {args.out_parquet}")

    # Sauvegarde NPZ (états texte + méta). Ne plante pas si arrays vides.
    np.savez_compressed(
        args.out_npz,
        state_before=df["state_before"].astype(str).values,
        state_after=df["state_after"].astype(str).values,
        label=df["label"].values,
        act_id=df["act_id"].astype(np.int32).values,
        seed=df["seed"].astype(np.int32).values if "seed" in df.columns else np.zeros(len(df), np.int32),
        step_idx=df["step_idx"].astype(np.int32).values if "step_idx" in df.columns else np.arange(len(df), dtype=np.int32),
        action_vocab=np.array(act_vocab, dtype=object)
    )
    print(f"Écrit NPZ -> {args.out_npz}")

if __name__ == "__main__":
    main()
