# audit_parquet.py
import pandas as pd

p = r'.\il_auto.parquet'
df = pd.read_parquet(p).sort_values(['seed','step_idx'])
print("Shape:", df.shape, "| Colonnes:", list(df.columns))

# 1) liens (hash_after -> hash_before du coup suivant dans la même seed)
g = df.groupby('seed', sort=False)
hb_next = g['hash_before'].shift(-1)
is_last = g['step_idx'].transform(lambda s: s==s.max())
links_ok = (df['hash_after'] == hb_next) | is_last
print("Liens OK:", round(links_ok.mean()*100, 4), "%")
broken = ~links_ok
print("Liens cassés:", int(broken.sum()))

if broken.any():
    b = df[broken].iloc[0]
    sid, k = int(b['seed']), int(b['step_idx'])
    print(f"\nExemple lien cassé @ seed={sid} step={k}")
    print(df[(df.seed==sid) & (df.step_idx.between(k-2,k+2))][
        ['step_idx','move','hash_before','hash_after']
    ])

# 2) détection de bruit "Invalid move" dans les états
bad = (df['state_before'].astype(str).str.contains('Invalid move', case=False, regex=False)
       | df['state_after'].astype(str).str.contains('Invalid move', case=False, regex=False))
print("Lignes avec 'Invalid move':", int(bad.sum()))

# 3) sauvegarde clean (drop liens cassés + bruit)
df_clean = df.loc[~broken & ~bad].reset_index(drop=True)
print("Après clean:", df_clean.shape)
df_clean.to_parquet(r'.\il_auto_clean.parquet', index=False)
print("Écrit -> .\\il_auto_clean.parquet")
