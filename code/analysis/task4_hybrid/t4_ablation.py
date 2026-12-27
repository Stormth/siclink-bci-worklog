"""Task 4 paired ablation on the team's 343 held-out glyphs. Reads caches only.

Run in exp260_task4 with the public dec.py and the official participant package.
This program only scores existing candidates. It does not run pixel MBR or submit.
"""
from pathlib import Path
import argparse
import importlib.util
import sys
import numpy as np

KIND_WEIGHT = np.array([1, 1, 1, .5, .05, .1, .1, .1, 0, 0], dtype=float)
N = 2748
HELD = np.random.default_rng(9).permutation(N)[:N // 8]


def top_indices(ll, k):
    if k == 1:
        return ll.argmax(1)[:, None]
    idx = np.argpartition(-ll, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(ll, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def rank_candidates(d, ids, ok, prior, rep, k):
    # rep is the denominator of the noise variance, not an instruction to
    # resample the recorded trials. The /20 variant is a diagnostic control.
    h, noise = d["H"].astype(float), d["noise"].astype(float)
    cov = h @ h.T + np.diag(noise ** 2 / rep)
    transform = np.linalg.cholesky(np.linalg.inv(cov))
    y = d["Y"][ids] @ transform
    p = d["P"] @ transform
    bias = -.5 * np.einsum("ij,ij->i", p, p)
    if not np.isfinite(bias).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite responses")
    bias[~ok] = -np.inf
    uniform = []
    weighted = []
    for j in range(0, len(y), 32):
        ll = y[j:j+32] @ p.T + bias
        uniform.append(top_indices(ll, k))
        weighted.append(top_indices(ll + prior, k))
    return np.concatenate(uniform), np.concatenate(weighted)


def evaluate(args, dec, score, mouse, images, kind, truth, crossfit):
    # Every held character is excluded from the pool even in a single fold.
    # Both priors share the mask. Kind 9 can contain pieces of held images.
    ok = (kind >= 0) & (kind < 8)
    ok[HELD] = False
    if not ok.sum() >= args.top_k:
        raise ValueError("Too few candidates")
    prior = np.zeros(len(ok))
    prior[ok] = np.log(KIND_WEIGHT[kind[ok]])
    rows = np.arange(len(HELD))
    if crossfit:
        groups = np.array_split(np.random.default_rng(3).permutation(rows), 5)
        mode = "crossfit"
    else:
        groups = [rows]
        mode = "external_oof" if args.oof else "same343"
    y_true = (truth[HELD] >= 128).astype("f4")
    picks = {key: np.empty((len(rows), args.top_k), dtype=int)
             for key in ("uniform20", "uniform5", "weighted5")}
    for fold, test in enumerate(groups):
        fit = np.setdiff1d(rows, test) if crossfit else None
        print(mouse, mode, "fold", fold + 1, flush=True)
        d = dec.data(mouse, 6, args.enc, args.dim, .5, fit=fit, oof=args.oof or False)
        if d["K"] != 5 or not np.array_equal(d["held"], HELD) or len(d["P"]) != len(images):
            raise ValueError("Incompatible feature, split or candidate cache")
        picks["uniform20"][test] = rank_candidates(d, HELD[test], ok, prior, 20, args.top_k)[0]
        a, b = rank_candidates(d, HELD[test], ok, prior, 5, args.top_k)
        picks["uniform5"][test], picks["weighted5"][test] = a, b
        del d
    # Score binary predictions and the quantized gray start reported in mbr.py
    # using exactly the same candidate for each pair. No hidden trials enter.
    results = {}
    details = {}
    for label, idx in picks.items():
        if not ok[idx].all():
            raise ValueError("Invalid candidate mask")
        details[label + "_indices"] = idx
        binary = (images[idx[:, 0]] >= 128).astype("f4")
        soft = np.rint((binary * .9 + .05) * 255) / 255
        for tag, pred in [("binary", binary), ("gray", soft)]:
            scores = np.asarray(score(pred, y_true, device=args.device, batch_size=32), float)
            if scores.shape != rows.shape or not np.isfinite(scores).all():
                raise ValueError("Incorrect OCF score array")
            results[label + "_" + tag] = scores
        print(mouse, mode, label, "kind counts", np.bincount(kind[idx[:, 0]], minlength=8),
              "binary", round(results[label+"_binary"].mean(), 4),
              "gray", round(results[label+"_gray"].mean(), 4), flush=True)
        if args.top_k > 1 and label != "uniform20":
            values = [results[label + "_binary"]]
            for rank in range(1, args.top_k):
                alt = (images[idx[:, rank]] >= 128).astype("f4")
                values.append(score(alt, y_true, device=args.device, batch_size=32))
            best = np.max(np.asarray(values), axis=0)
            details[label + "_oracle"] = best
            print(label, "top-k oracle OCF (diagnostic only)", round(best.mean(), 4), flush=True)
    print("Changed top-1 by prior", np.sum(picks["uniform5"][:, 0] != picks["weighted5"][:, 0]))
    np.savez_compressed(args.out / f"{mouse}_{mode}.npz", held=HELD, **details, **results)
    return results


def report(label, values):
    # Average mice first, then resample character indices, preserving pairing.
    print(label, "paired OCF difference, 95% percentile bootstrap over characters")
    idx = np.random.default_rng(91).integers(0, len(HELD), (5000, len(HELD)))
    for name, x, y in [
        ("denominator 20 minus 5", "uniform20_binary", "uniform5_binary"),
        ("uniform minus public priors", "uniform5_binary", "weighted5_binary"),
        ("binary minus gray", "weighted5_binary", "weighted5_gray"),
        ("old end-to-end gap", "uniform20_binary", "weighted5_gray"),
    ]:
        delta = values[x] - values[y]
        lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
        print(f"  {name:<30} {delta.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", type=Path, default=Path.cwd(), help="directory with exp260_task4/dec.py")
    ap.add_argument("--participant", type=Path, required=True, help="participant_package_en")
    ap.add_argument("--pictures", type=Path, required=True, help="train/pictures.npz")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/siclink260"))
    ap.add_argument("--out", type=Path, required=True, help="fresh output directory")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mouse", choices=["mice1", "mice2", "both"], default="both")
    ap.add_argument("--enc", default="avg")
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--mode", choices=["same", "crossfit", "both"], default="both")
    ap.add_argument("--oof", default="", help="optional prefix of separate OOF files in cache, with --mode same")
    args = ap.parse_args()
    if args.top_k < 1 or args.dim < 1:
        ap.error("positive top-k and dim required")
    if args.oof and args.mode != "same":
        ap.error("External OOF supersedes split calibration. Use --mode same --oof PREFIX")
    spec = importlib.util.spec_from_file_location("public_dec", args.exp.resolve() / "dec.py")
    dec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dec)
    dec.T = args.cache.resolve()
    sys.path.insert(0, str(args.participant.resolve()))
    from src.ocf.score import score
    with np.load(args.pictures, allow_pickle=False) as data:
        truth = data["images"]
    with np.load(dec.T / "poolx.npz", allow_pickle=False) as data:
        images, kind = data["images"], data["kind"].astype(int)
    if truth.shape != (N, 64, 64) or kind.shape != (len(images),):
        raise ValueError("Invalid picture or kind shape")
    if not np.array_equal(images[:N], truth) or np.any(kind[:N] != 0):
        raise ValueError("Pool prefix does not equal train/pictures.npz in original order")
    args.out.mkdir(parents=True, exist_ok=False)
    mice = ["mice1", "mice2"] if args.mouse == "both" else [args.mouse]
    for cf in ([False, True] if args.mode == "both" else [args.mode == "crossfit"]):
        scores = []
        for mouse in mice:
            r = evaluate(args, dec, score, mouse, images, kind, truth, cf)
            report(mouse, r)
            scores.append(r)
        if len(mice) == 2:
            report("two-mouse average", {key: (scores[0][key]+scores[1][key])/2 for key in scores[0]})


if __name__ == "__main__":
    main()
