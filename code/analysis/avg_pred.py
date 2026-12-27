import numpy as np, time
from pathlib import Path
T=Path('/work/2026/guotianhang/siclink/moranzavdi_repro/work')
for m in ('mice1','mice2'):
    t0=time.time(); zs=[np.load(T/f'e_{m}_6pc{i}.npz') for i in range(4)]
    n,d=zs[0]['pred'].shape
    acc=np.zeros((n,d),'f4')
    for z in zs:
        acc += z['pred'].astype('f4',copy=False)
    acc *= .25
    np.savez(T/f'e_{m}_6avg.npz',pred=acc.astype('f2'),held=zs[0]['held'],W=zs[0]['W'])
    print(m,acc.shape,'mean/std',float(acc.mean()),float(acc.std()),'time',round(time.time()-t0,1),flush=True)
