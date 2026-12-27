import numpy as np
from pathlib import Path
P=Path('/work/2026/guotianhang/siclink/new_dec25/public_task4/four_tasks_data')
S=np.load(P/'similarity.npy').astype(np.float32)
ref=np.load(P/'reference.npz')['character']
order=[f'test_{t}_pic{i}' for t,n in (('task1',2720),('task2',5496),('task3',21984),('task4',600)) for i in range(n)]
idx={s:i for i,s in enumerate(order)}
z=np.load(P/'order_answers_task2.npz')
for m in ['mice1','mice2']:
 ids=z[m+'_ids'].astype(str); top=z[m+'_top']; p=z[m+'_p'].astype(np.float64); pn=p/p.sum(1,keepdims=True)
 rows=np.array([idx[s] for s in ids]); refc=ref[rows].astype(np.int64)
 D=top.shape[1]
 arg=top[np.arange(len(ids)),pn.argmax(1)]
 print(m,'ref==argmax',float((refc==arg).mean()),'#ref not in top',(~np.isin(refc,top)).sum())
 # MBR over top candidates
 E=np.einsum('ic,ijc->ij',pn,S[top[:,:,None],top[:,None,:]])
 mb=top[np.arange(len(ids)),E.argmax(1)]
 print(m,'mb==ref',float((mb==refc).mean()),'changes',int((mb!=refc).sum()),'mb==argmax',float((mb==arg).mean()))
