# build_prior.py
import csv, glob, collections, json, math, os, sys

FILES = glob.glob(os.path.join("lb_out_turn1", "**", "graph_K1-*.csv"), recursive=True)
if not FILES:
    print("Aucun CSV trouvé sous lb_out_turn1/**/graph_K1-*.csv")
    sys.exit(1)

counts = collections.Counter()
edges = 0
for path in FILES:
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or 'e' not in r.fieldnames:
            continue
        for row in r:
            counts[row['e']] += 1
            edges += 1

if edges == 0:
    print("0 arêtes lues (colonnes inattendues ?).")
    sys.exit(1)

total = sum(counts.values())
# Fréquence relative -> lissage log -> min-max [0,1]
prior_tmp = {k: math.log(1.0 + 1000.0 * (v/total)) for k, v in counts.items()}
mn, mx = min(prior_tmp.values()), max(prior_tmp.values())
prior = {k: (v - mn) / (mx - mn) if mx > mn else 0.0 for k, v in prior_tmp.items()}

with open("prior_type.json", "w") as f:
    json.dump(prior, f, indent=2)

top = sorted(prior.items(), key=lambda x: -x[1])[:10]
print(f"OK: {len(FILES)} fichiers, {edges} arêtes. Top types:")
for k, v in top:
    print(f"  {k:20s} -> {v:.3f}")
