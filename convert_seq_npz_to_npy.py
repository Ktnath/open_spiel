import os, glob, numpy as np, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
args = ap.parse_args()

paths = sorted(glob.glob(os.path.join(args.data_dir, "seq_*.npz")))
assert paths, f"no seq_*.npz in {args.data_dir}"

for p in paths:
    base = p[:-4]  # drop .npz
    px, py = base + "_X.npy", base + "_y.npy"
    if os.path.exists(px) and os.path.exists(py):
        print(f"skip (exists): {px}, {py}")
        continue
    with np.load(p) as z:
        X = z["X"].astype(np.float32, copy=False)
        y = z["y"].astype(np.int64,  copy=False)
    np.save(px, X)   # ~27.5 MiB/shard si X a ~7.2M floats
    np.save(py, y)
    print(f"wrote: {px}, {py}")
