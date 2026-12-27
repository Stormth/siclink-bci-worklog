import numpy as np,time
from pathlib import Path
W=Path('/work/2026/guotianhang/siclink/moranzavdi_repro/work')
D=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/siclink_chinese_character_decoding_dataset')
pics=np.load(D/'train/pictures.npz')['images'].astype(np.uint8)
z=np.load(W/'font_table.npz',allow_pickle=True); im=z['images'].astype(np.uint8); istr=z['is_train']
# extras = those not exact byte match training
seen={r.tobytes() for r in pics}; keep=np.array([r.tobytes() not in seen for r in im]); f=im[keep]
e=np.load(W/'e_mice1_6avg.npz'); held=e['held']; print('held',held.shape,'font extras',f.shape)
def nrst(A,B,ch=1000):
 out=[]
 for i in range(0,len(A),ch):
  a=(A[i:i+ch]>=128).reshape(len(A[i:i+ch]),-1).astype(np.float32); b=(B>=128).reshape(len(B),-1).astype(np.float32)
  out.append((a.sum(1)[:,None]+b.sum(1)[None]-2*a@b.T).min(1))
 return np.concatenate(out)
t0=time.time(); nf=nrst(f,pics); print('extras near ANY train: <=12',int((nf<=12).sum()),'<=20',int((nf<=20).sum()),'<=40',int((nf<=40).sum()),'min',nf.min(),round(time.time()-t0,1))
nh=nrst(f,pics[held]); print('extras near CHECK: <=12',int((nh<=12).sum()),'<=20',int((nh<=20).sum()),'<=40',int((nh<=40).sum()),'min',nh.min())
# T1 candidates
t1=np.load('/work/2026/guotianhang/siclink/assets/t1_candidates_340.npz',allow_pickle=True)
try: t1im=t1['images_gray'].astype(np.uint8)
except: t1im=t1['images'].astype(np.uint8)
print('t1 shape',t1im.shape)
nt=nrst(f,t1im); print('extras near T1 <=60',int((nt<=60).sum()),'<=20',int((nt<=20).sum()))
# which check are matched by extras <=12?
print('check chars with a near extra <=12 (per training)',len(np.unique(nh[nh<=12])) if False else (nh<=12).sum())
pcts=np.percentile(nf,[0,1,5,10,50]); print('nf pct',pcts)
