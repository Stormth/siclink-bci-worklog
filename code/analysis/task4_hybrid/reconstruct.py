"""Full-pool, repeat-aware reconstruction. No test responses used to train/calibrate."""
from pathlib import Path
import argparse, sys
import numpy as np
import torch
from retrieve import HELD, K, N, POOLS, read, fit, say


def sample(a, data, method, temp, seed):
    p, y, q, kind, ids = data
    prior = torch.tensor(K[kind], device='cuda').log()
    prior[HELD] = -torch.inf
    prior[torch.tensor(kind==2,device='cuda')] = -torch.inf
    groups = [np.arange(len(ids))] if a.test or a.same else np.array_split(
        np.random.default_rng(3).permutation(len(ids)), 5)
    count = (a.steps+19)//20 * 64
    draws = np.empty((len(ids),count),dtype='i4')
    top = np.empty(len(ids),dtype='i4')
    confidence = np.empty(len(ids),dtype='f4')
    rng = torch.Generator(device='cuda').manual_seed(seed)
    for group in groups:
        train = HELD if a.test or a.same else np.setdiff1d(HELD, HELD[group])
        x0,y0,g,L = fit(p[:,:300],y[:,:,:300],train,method,20 if a.test else 5)
        z = (q[group,:300]-y0) @ L
        blocks = []
        for b in p[:,:300].split(80000):
            x = ((b-x0)*g) @ L
            blocks.append(z @ x.T - .5*x.square().sum(1))
        ll = torch.cat(blocks,1) + prior
        del blocks
        prob = torch.softmax(ll/temp,1)
        confidence[group],top[group] = [v.cpu().numpy() for v in prob.max(1)]
        draws[group] = torch.multinomial(prob,count,True,generator=rng).cpu().numpy()
        del ll,prob
    assert np.all(np.isfinite(confidence)) and not np.isin(draws,HELD).any()
    say('sample',method,temp,'mean confidence',round(float(confidence.mean()),4),
        'top kinds',np.bincount(kind[top]).tolist())
    return draws, top, confidence


def optimize(a, samples, initial, seed, draw):
    # Same objective, update schedule and 64 draws per 20 updates as public mbr.py.
    torch.manual_seed(seed)
    out=[]
    for start in range(0,len(initial),24):
        x=initial[start:start+24]
        y=samples[start:start+24]
        logits=torch.logit(x.clamp(.03,.97)).detach().requires_grad_(True)
        opt=torch.optim.Adam([logits],lr=a.lr)
        for i in range(a.steps):
            if i%20==0:
                j=i//20*64
                tg=draw.targets(logits.detach().sigmoid(),y[:,j:j+64].float())
            subset=torch.rand(len(x),64,device='cuda').argsort(1)[:,:a.n]
            obj=draw.score(logits.sigmoid(),tg,subset)
            opt.zero_grad(set_to_none=True)
            (-obj.mean(1).sum()).backward()
            opt.step()
            opt.param_groups[0]['lr']=a.lr*(1-i/a.steps)+.02
        out.append(logits.detach().sigmoid())
        if start%120==0:
            say('drawing',start+len(x),'of',len(initial))
    return torch.cat(out)


def main(a):
    sys.path.insert(0,str(a.exp.resolve()))
    sys.path.insert(0,str(a.data.resolve()/'participant_package_en'))
    from src.ocf.score import score
    import draw
    data=read(a)
    ids=data[-1]
    plans={}
    for method in a.methods:
        plans[method]=sample(a,data,method,a.temp,a.seed)
    del data
    torch.cuda.empty_cache()
    pool=np.load(a.cache/f'poolx_{a.pool}.npz')['images']
    if not a.test:
        truth=np.load(a.data/'siclink_chinese_character_decoding_dataset/train/pictures.npz')['images']
        assert np.array_equal(pool[:N],truth)
        target=(truth[ids]>=128).astype('f4')
    for method,(idx,top,conf) in plans.items():
        out=Path(f'{a.prefix}_{a.mouse}_{method}.npz')
        if out.exists():
            raise FileExistsError(out)
        samples=torch.from_numpy(pool[idx]>=128).cuda()
        base=torch.from_numpy(pool[top]>=128).cuda().float()
        z=base*.9+.05
        if a.start=='consensus':
            # Smooth votes for uncertain strokes, preserve edges of the best proposal.
            vote=samples.float().mean(1)
            z=(.58*base+.42*vote).clamp(.03,.97)
        image=optimize(a,samples,z,a.seed,draw)
        assert torch.isfinite(image).all()
        x=(image*255).round().byte().cpu().numpy()
        result=dict(ids=ids, images=x, confidence=conf, best=top, method=method,
                    pool=a.pool, test=a.test, same=a.same, temp=a.temp, steps=a.steps,
                    start=a.start, seed=a.seed, n=a.n, lr=a.lr)
        if not a.test:
            def ocf(array):
                return score(array,target,device='cuda:0',batch_size=128)
            scores=ocf(x.astype('f4')/255)
            base_ocf=ocf(base.cpu().numpy())
            result.update(ocf=scores,base_ocf=base_ocf)
            say(method,'top1',base_ocf.mean(),'drawn',scores.mean(),'SE',scores.std()/len(x)**.5)
        with out.open('xb') as f:
            np.savez_compressed(f,**result)
        say('saved',out)
        del samples


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mouse',choices=['mice1','mice2'])
    ap.add_argument('pool',choices=POOLS)
    ap.add_argument('prefix')
    ap.add_argument('--methods',nargs='+',choices=['ref','diag','smooth','hybrid'],default=['ref','hybrid'])
    ap.add_argument('--cache',type=Path,default=Path('../work'))
    ap.add_argument('--data',type=Path,default=Path('../../new_dec25/extracted/siclink_competition_files'))
    ap.add_argument('--exp',type=Path,default=Path('../this_work/scripts/exp260_task4'))
    ap.add_argument('--steps',type=int,default=60)
    ap.add_argument('--n',type=int,default=24)
    ap.add_argument('--lr',type=float,default=.15)
    ap.add_argument('--temp',type=float,default=2.)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--start',choices=['best','consensus'],default='best')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--test',action='store_true')
    mode.add_argument('--same',action='store_true')
    main(ap.parse_args())
