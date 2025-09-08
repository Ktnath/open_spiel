import pandas as pd, numpy as np, re

PARQUET_IN  = r'.\il_auto_clean.parquet'
NPZ_OUT     = r'.\il_auto_clean.npz'
PARQUET_OUT = r'.\il_auto_clean_filtered.parquet'  # (optionnel)

df = pd.read_parquet(PARQUET_IN)

# 1) Dé-tabulation / normalisation légère (optionnel mais conseillé)
def normalize_ascii(s: str) -> str:
    if not isinstance(s, str): return s
    s = s.replace('\r\n', '\n').replace('\r', '\n')
    s = s.replace('\t', '    ')        # tabs -> 4 espaces
    s = re.sub(r'\s+\n', '\n', s)      # trailing spaces en fin de ligne
    s = re.sub(r'\n{3,}', '\n\n', s)   # pas plus de 2 sauts de ligne
    return s.strip()

for col in ["state_before", "state_after"]:
    if col in df.columns:
        df[col] = df[col].apply(normalize_ascii)

# 2) Filtrer les lignes “inexploitables” (état vide)
mask_ok = df["state_before"].astype(str).str.len().gt(0) & \
          df["state_after"].astype(str).str.len().gt(0)
bad = (~mask_ok).sum()
print(f"Lignes supprimées (état vide): {bad}")
df = df[mask_ok].reset_index(drop=True)

# 3) Encodage des actions (tu as déjà la colonne 'label')
df["act_id"], act_vocab = pd.factorize(df["label"].astype(str).str.strip())
print(f"Nb d'actions distinctes: {len(act_vocab)}")

# 4) Split par seed (évite fuite d’info)
seeds = df["seed"].unique()
split_idx = int(0.9 * len(seeds))
train_seeds = set(seeds[:split_idx])
is_train = df["seed"].isin(train_seeds).values

# 5) Sauvegarde NPZ “brut” (string states + ids)
np.savez_compressed(
    NPZ_OUT,
    state_before=df["state_before"].astype(str).values,
    state_after=df["state_after"].astype(str).values,
    label=df["label"].astype(str).values,
    act_id=df["act_id"].values.astype(np.int32),
    seed=df["seed"].values.astype(np.int32),
    step_idx=df["step_idx"].values.astype(np.int32),
    is_train=is_train.astype(np.bool_),
    action_vocab=np.array(act_vocab, dtype=object)
)

# 6) (Optionnel) réécrire un parquet “filtré/normalisé”
df.to_parquet(PARQUET_OUT, index=False)
print(f"Écrit NPZ -> {NPZ_OUT}")
print(f"Écrit Parquet filtré -> {PARQUET_OUT}")
