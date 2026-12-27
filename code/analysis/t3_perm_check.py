import numpy as np
from pathlib import Path
P=Path('/work/2026/guotianhang/siclink/new_dec25/public_task4/four_tasks_data')
ref=np.load(P/'reference.npz')['character']
order=[f'test_{t}_pic{i}' for t,n in (('task1',2720),('task2',5496),('task3',21984),('task4',600)) for i in range(n)]
idx={s:i for i,s in enumerate(order)}
z=np.load(P/'order_answers_task3.npz')
for rec in ['mice1_session1','mice1_session2','mice1_session3','mice1_session4','mice2_session1','mice2_session2','mice2_session3','mice2_session4']:
 ids=z[rec+'_ids'].astype(str); top=z[rec+'_top'].astype(np.int32); p=z[rec+'_p'].astype(np.float64)
 rows=np.array([idx[s] for s in ids]); refc=ref[rows].astype(np.int32)
 isperm=(len(np.unique(refc))==2748)
 print(rec,'is permutation?',isperm, 'unique',len(np.unique(refc)))
 # check ref char belongs top and row index unique etc
