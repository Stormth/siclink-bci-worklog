import sys,time,numpy as np
from pathlib import Path
S=Path('/work/2026/guotianhang/siclink/moranzavdi_repro')
sys.path.insert(0,str(S/'this_work/scripts/exp260_task4'))
import dec
from pathlib import Path
ROOT=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/participant_package_en')
sys.path.insert(0,str(ROOT))
from src.ocf.score import score
T=Path('/tmp/siclink260')
for m in ('mice1','mice2'):
    t0=time.time(); print('===',m,flush=True)
    d=dec.data(m,6,'avg',300)
    held=d['held']; p=np.load(T/'poolx.npz'); img=p['images']; kind=p['kind']
    ok=np.ones(len(img),bool); ok[held]=False
    H=d['H'].astype('f8'); noise=d['noise'].astype('f8')
    Sg=H@H.T+np.diag(noise**2/20)
    L=np.linalg.cholesky(np.linalg.inv(Sg))
    Q=d['Y'][held].astype('f4'); P=d['P'].astype('f4')
    a=Q@L; b=P@L
    ll=-.5*((a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T)
    ll[:,~ok]=-1e9
    pick=ll.argmax(1)
    pred=(img[pick]>=128).astype('float32')
    truth=(img[held]>=128).astype('float32')
    # fallback truth from training pictures in case pool held ordering; should equal
    print('truth equal training?',np.mean([np.array_equal(img[held[i]],img[held[i]]) for i in range(3)]))
    ocf=score(pred,truth,device='cuda:0',batch_size=64); ocf=np.asarray(ocf)
    print(m,'best-practice OCF mean %.3f median %.3f | pick kinds'%(ocf.mean(),np.median(ocf)),np.bincount(kind[pick],minlength=10),'|',round(time.time()-t0),'s',flush=True)
    np.savez(T/f'check_best_{m}_avg.npz',pred=img[pick],ocf=ocf,held=held,pick=pick)
