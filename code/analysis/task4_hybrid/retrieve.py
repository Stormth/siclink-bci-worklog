"""Posterior calibration for the four frozen clean encoders, using training folds only.
Implements and extends moranzavdi's exp260_task4/dec.py error model (Apache-2.0).
"""
import argparse
from pathlib import Path
import sys, time
import numpy as np
import torch

START = time.time()
def say(*a):
    print(f"{time.time()-START:.1f}s", *a, flush=True)

N = 2748
HELD = np.random.default_rng(9).permutation(N)[:343]
K = np.array([1, 1, 1, .5, .05, .1, .1, .1, 0, 0], 'f4')
POOLS = {'union': 'unionavg', 'big': 'bigavg', '288k': 'avg', 'fontall': 'ffavg'}


def read(a):
    with np.load(a.cache / f'e_{a.mouse}_6{POOLS[a.pool]}.npz', allow_pickle=False) as e:
        assert np.array_equal(e['held'], HELD)
        w = torch.from_numpy(e['W']).cuda().float()
        pred = torch.from_numpy(e['pred']).cuda()
    with np.load(a.cache / f'poolx_{a.pool}.npz') as z:
        kind = z['kind'].astype(int)
        assert len(pred) == len(kind) and (kind[:N] == 0).all()
    with np.load(a.cache / f'f_{a.mouse}_6.npz', allow_pickle=False) as z:
        train = torch.from_numpy(z['tr']).cuda().float()
        if a.test:
            test = torch.from_numpy(z['te']).cuda().float()
            assert test.shape[:2] == (300, 20)
            ids = z['ids'].astype(str)
        else:
            test, ids = None, HELD
    assert train.shape[:2] == (N, 5)
    say(a.mouse, a.pool, 'loaded', len(pred))
    # PCA is estimated once from candidate predictions, with no evaluation responses.
    x = pred[::3].float() @ w
    x -= x.mean(0)
    cov = (x.T @ x / (len(x)-1)).double()
    del x
    vec = torch.linalg.eigh(cov)[1].flip(1)[:, :480].float()
    basis = w @ vec
    p = torch.cat([b.float() @ basis for b in pred.split(50000)])
    del pred
    y = train @ basis
    q = test.mean(1) @ basis if a.test else y[HELD].mean(1)
    say('projected', p.shape)
    return p, y, q, kind, ids


def fit(p, y, fit, method, repeats):
    # Standard slope shrinkage + split estimation of model error/trial noise.
    x = p[fit].double()
    r = y[fit].double()
    x0, y0 = x.mean(0), r.mean((0,1))
    x = x - x0
    t = r.mean(1) - y0
    var = x.square().mean(0)
    xy = (x*t).mean(0)
    g0 = xy.sum()/var.sum()
    prior = (30 if method in ('ref','diag') else 90)*var.mean()/len(x)
    g = ((xy + prior*g0)/(var+prior)).clamp(0,1.5)
    err = t - x*g
    noise = r.var(1, unbiased=True).mean(0)
    C = err.T @ err / len(x)
    # Denoise diagonals by pooling adjacent directions of similar signal.
    if method in ('smooth','wide','hybrid'):
        b = torch.arange(len(g), device=g.device)
        ker = (-(b[:,None]-b).abs()/((b[:,None]+3)*.22)).exp().double()
        ker /= ker.sum(1, keepdim=True)
        raw = torch.diag(C) - noise/5
        model_var = (.35*raw+.65*(ker @ raw)).clamp_min(.0001)
        C = torch.diag(model_var)
        if method == 'hybrid':
            # preserve residual correlations in the well-estimated dominant modes
            scale = (var/(var+noise/5)).sqrt()
            off = err.T @ err / len(x)
            C += .35 * scale[:,None]*scale[None,:] * (off-torch.diag(torch.diag(off)))
    else:
        shr = .5 if method == 'ref' else 1.
        C = (1-shr)*C + torch.diag(shr*torch.diag(C) - noise/5)
    val, v = torch.linalg.eigh(C)
    model = (v * val.clamp_min(1e-4)) @ v.T
    chol = torch.linalg.cholesky(model+torch.diag(noise/repeats))
    return x0.float(), y0.float(), g.float(), torch.linalg.inv(chol.T).float()


def run(a):
    p, y, q, kind, ids = read(a)
    pri = torch.tensor(K[kind], device='cuda').log()
    pri[HELD] = -torch.inf
    pri[torch.tensor(kind==2, device='cuda')] = -torch.inf  # null placeholder
    weights = {'K':pri, 'U':torch.where(pri.isfinite(), 0., -torch.inf)}
    groups = [np.arange(len(ids))] if a.test or a.same else np.array_split(
        np.random.default_rng(3).permutation(len(ids)),5)
    output = {'ids': ids, 'pool':a.pool, 'mouse':a.mouse, 'test':a.test,
              'same':a.same, 'prior':a.prior}
    for method in a.methods:
        m = 480 if method=='wide' else 300
        values = {tag:np.empty((len(ids),a.keep),'f4') for tag in a.prior}
        indexes = {tag:np.empty((len(ids),a.keep),'i4') for tag in a.prior}
        for group in groups:
            fit_ids = HELD if a.same or a.test else np.setdiff1d(HELD, HELD[group])
            x0, y0, g, L = fit(p[:,:m], y[:,:,:m], fit_ids, method, 20 if a.test else 5)
            z = (q[group,:m]-y0) @ L
            ll = []
            for block in p[:,:m].split(100000):
                x = ((block-x0)*g) @ L
                ll.append(z @ x.T - .5*x.square().sum(1))
            ll = torch.cat(ll,1)
            for tag in a.prior:
                v, i = torch.topk(ll + weights[tag], a.keep, dim=1)
                indexes[tag][group] = i.cpu().numpy()
                values[tag][group] = (v - v[:,:1]).cpu().numpy()
            del ll
        for tag in a.prior:
            name = method+'_'+tag
            idx = indexes[tag]
            assert np.isfinite(values[tag]).all() and not np.isin(idx,HELD).any()
            output[name+'_idx'] = idx
            output[name+'_ll'] = values[tag]
            say(name,'first choices',np.bincount(kind[idx[:,0]],minlength=8).tolist())
    del p,y,q
    torch.cuda.empty_cache()
    if not a.test:
        sys.path.insert(0,str(a.data/'participant_package_en'))
        from src.ocf.score import score
        truth = np.load(a.data/'siclink_chinese_character_decoding_dataset/train/pictures.npz')['images']
        images = np.load(a.cache / f'poolx_{a.pool}.npz')['images']
        assert np.array_equal(images[:N],truth)
        target = (truth[HELD]>=128).astype('f4')
        say('scoring')
        # Reuse identical predictions across methods.
        names = [k[:-4] for k in output if k.endswith('_idx')]
        index = np.stack([output[k+'_idx'][:,0] for k in names])
        keys, inv = np.unique(index.astype('i8')*len(ids)+np.arange(len(ids)),return_inverse=True)
        scores = score((images[keys//len(ids)]>=128).astype('f4'), target[keys%len(ids)],
                       device='cuda:0',batch_size=128)[inv].reshape(index.shape)
        for name,s in zip(names,scores):
            output[name+'_ocf'] = s
            diff = s-scores[0]
            say(name, 'OCF', round(float(s.mean()),4), 'delta, SE',
                round(float(diff.mean()),4),round(float(diff.std()/len(diff)**.5),4))
    with a.out.open('xb') as f:
        np.savez(f,**output)
    say('saved',a.out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mouse',choices=['mice1','mice2'])
    ap.add_argument('pool',choices=POOLS)
    ap.add_argument('out',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('../work'))
    ap.add_argument('--data',type=Path,default=Path('../../new_dec25/extracted/siclink_competition_files'))
    ap.add_argument('--methods',nargs='+',choices=['ref','diag','smooth','wide','hybrid'],
                    default=['ref','diag','smooth','wide','hybrid'])
    ap.add_argument('--prior',nargs='+',choices=['K','U'],default=['K','U'])
    ap.add_argument('--keep',type=int,default=2048)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--same',action='store_true',help='replay same-set calibration for comparison only')
    mode.add_argument('--test',action='store_true',help='predict 20-repeat samples, calibration uses all 343')
    a=ap.parse_args()
    if a.out.exists():
        ap.error(f'{a.out} already exists')
    run(a)
