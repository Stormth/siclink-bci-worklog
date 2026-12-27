"""Recompute T2/T3 expected utility for every possible character, using top-64 belief.
No scores here have been measured on Kaggle labels. Uses only public derived data.
"""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.sparse import csr_matrix

N = 2748


def read_matrix(path):
    with np.load(path, allow_pickle=False) as z:
        keys = [key for key in z.files if z[key].shape == (N, N)]
        if len(keys) != 1:
            raise ValueError(f"Expected one {N} x {N} prediction-by-reference matrix. Found {keys}")
        return z[keys[0]].astype(float)


def gap_types(order, rec):
    # 0 = isolated, 1 = preceding gap, 2 = next gap, 3 = both, -1 = unclear.
    nxt = order["next_character"].astype(int)
    edge = order["certainty"].astype(float) > .5
    prev = np.full_like(nxt, -1)
    p, i = np.nonzero(edge)
    prev[p, nxt[p, i]] = i
    if np.sum(prev >= 0) != len(i):
        raise ValueError("Non-unique reliable edges")
    passes = order["pass_of_trial"][rec].astype(int)
    gap = 10 - passes.sum(1)
    gap[(np.diff(np.sort(passes, axis=1), axis=1) == 0).any(1)] = -1
    col = np.arange(N)
    a, b = prev[gap, col], nxt[gap, col]
    ok = (gap >= 0) & (a >= 0) & edge[gap, col] & (gap[a] >= 0) & (gap[b] >= 0)
    return np.where(ok, (gap[a] == gap) * 1 + (gap[b] == gap) * 2, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("public", type=Path, help="Kaggle dataset .zip or extracted directory")
    ap.add_argument("--exact", type=Path, help="Optional Day 14 pictures2748_exact.npz in original order")
    args = ap.parse_args()
    archive = None if args.public.is_dir() else ZipFile(args.public)

    def load(name):
        f = args.public / name if archive is None else io.BytesIO(archive.read(name))
        return np.load(f, allow_pickle=False)

    u = read_matrix(args.exact) if args.exact else load("similarity.npy").astype(float)
    if u.shape != (N, N) or not np.allclose(np.diag(u), 100) or not np.isfinite(u).all():
        raise ValueError("Check utility table, format should be U[prediction,truth], diagonal = 100")
    ref = load("reference.npz")["character"].astype(int)
    order = load("order.npz")
    ut = np.ascontiguousarray(u.T)
    print("Using", args.exact or "public similarity.npy", "with normalized top-64 probabilities")
    for task, base, count in [(2, 2720, 1), (3, 8216, 4)]:
        z = load(f"order_answers_task{task}.npz")
        total = 2 * count * N
        seen = np.zeros(total, int)
        groups, slots = [], []
        for r in range(2 * count):
            mouse = 1 + r // count
            key = f"mice{mouse}" + (f"_session{r % count + 1}" if task == 3 else "")
            ids = z[key + "_ids"].astype(str)
            ix = np.array([int(s.removeprefix(f"test_task{task}_pic")) for s in ids])
            if not ((ix >= 0) & (ix < total)).all():
                raise ValueError("Unexpected sample ids")
            np.add.at(seen, ix, 1)
            chosen = ref[base + ix]
            p, t = z[key + "_p"].astype(float), z[key + "_top"].astype(int)
            if p.shape != (N, 64) or (p < 0).any() or not (p.sum(1) > 0).all():
                raise ValueError("Unexpected posterior")
            p /= p.sum(1, keepdims=True)
            q = csr_matrix((p.ravel(), t.ravel(), np.arange(N + 1) * 64), shape=(N, N))
            e = q @ ut
            current = e[np.arange(N), chosen]
            gain = e.max(1) - current
            groups.append(np.column_stack([np.full(N, mouse), p.max(1), 100 - current, gain]))
            if task == 3:
                loss = p * (100 - u[chosen[:, None], t])
                slots.append(np.column_stack([np.full(N, mouse), gap_types(order, r),
                    np.bincount(t.ravel(), weights=p.ravel(), minlength=N),
                    np.bincount(t.ravel(), weights=loss.ravel(), minlength=N)]))
        if not (seen == 1).all():
            raise ValueError("IDs must cover each row once")
        m, confidence, loss, gain = np.concatenate(groups).T
        print(f"T{task}  rows={total}  better={(gain>1e-8).sum()}  model-implied LB delta={gain.mean()/3:.7f}")
        for mouse in [1, 2]:
            for label, mask in [("all", m==mouse), ("pmax<0.5", (m==mouse)&(confidence<.5))]:
                if mask.any():
                    print(f"  mouse{mouse} {label}  rows={mask.sum()}  expected OCF={100-loss[mask].mean():.3f}  task loss share={loss[mask].sum()/loss.sum():.2%}")
        if slots:
            m, types, mass, risk = np.concatenate(slots).T
            for mouse in [1, 2]:
                for g, desc in enumerate(["isolated", "previous missing", "next missing", "both missing", "unclear"]):
                    mask = (m == mouse) & (types == (g if g < 4 else -1))
                    if mass[mask].sum() > 0:
                        print(f"  mouse{mouse} {desc}  slots={mask.sum()}  expected OCF={100-risk[mask].sum()/mass[mask].sum():.2f}  mouse loss share={risk[mask].sum()/risk[m==mouse].sum():.2%}")


if __name__ == "__main__":
    main()
