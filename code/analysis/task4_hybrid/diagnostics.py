"""Check correspondence to Day 28 and the change on hard-to-match characters."""
from pathlib import Path
import numpy as np
from compare import HELD, summary, load


def nearest():
    with np.load('../work/pool_fullfont.npz', allow_pickle=False) as z:
        img=z['images']
        a=(img[HELD]>=128).reshape(len(HELD),-1).astype('f4')
        b=(img[z['kind']==1]>=128).reshape(-1,4096).astype('f4')
    overlap=a@b.T
    union=a.sum(1)[:,None]+b.sum(1)[None,:]-overlap
    return (overlap/np.maximum(union,1)).max(1)


def main():
    for m,s in [(1,'u'),(2,'g')]:
        with np.load(f'../work/final_mice{m}_{s}.npz') as old, np.load(f'check_mice{m}.npz') as check:
            assert np.array_equal(old['ids'].astype(str),check['ids'])
            print(f'Mouse {m}, matched first choices against Day 28, public prior',
                  int((old['best']==check['ref_K_idx'][:,0]).sum()),'uniform',
                  int((old['best']==check['ref_U_idx'][:,0]).sum()),'out of 300')
    vals=nearest()
    far=np.argsort(vals)[:len(vals)//2]
    near=np.argsort(vals)[len(far):]
    print('Centered IoU with closest additional font glyph. Median',np.median(vals))
    baseline=[]
    candidate=[]
    for seed,ref,hy,vote in [(0,'pair','pair','vote'),(17,'repeat','repeat','vote17')]:
        b=load(ref+'_mice1_ref.npz')
        h=load(hy+'_mice1_hybrid.npz')
        c=load(vote+'_mice1_hybrid.npz')
        print('Mouse 1 seed',seed)
        summary('reference',b,b)
        summary('hybrid',h,b)
        summary('hybrid + vote',c,b)
        summary('vote relative to hybrid',c,h)
        baseline.append(b)
        candidate.append(c)
    x=np.mean(candidate,0)
    b=np.mean(baseline,0)
    print('Averaged scores across two seeds, same 343 glyphs')
    summary('mouse 1',x,b)
    for name,group in [('low font overlap',far),('high font overlap',near)]:
        d=x[group]-b[group]
        ci=np.quantile(np.random.default_rng(8).choice(d,(10000,len(d))).mean(1),[.025,.975])
        print(name,'n',len(group),'reference',round(b[group].mean(),4),'candidate',round(x[group].mean(),4),
              'difference',round(d.mean(),4),'CI',ci.round(4))


if __name__=='__main__':
    main()
