import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment as lsa
P=Path('/work/2026/guotianhang/siclink/new_dec25/public_task4/four_tasks_data')
ref=np.load(P/'reference.npz')['character']
order=[f'test_{t}_pic{i}' for t,n in (('task1',2720),('task2',5496),('task3',21984),('task4',600)) for i in range(n)]
idx={s:i for i,s in enumerate(order)}
z3=np.load(P/'order_answers_task3.npz'); z2=np.load(P/'order_answers_task2.npz')
def analyze(task,rec,ids,top,p,row0):
    ids=ids.astype(str); rows=np.array([idx[s] for s in ids]);
    refc=ref[rows].astype(np.int32)
    uniq=len(np.unique(refc))
    pn=(p.astype(np.float64)/p.sum(1,keepdims=True))
    # map top probability to full
    Pf=np.zeros((len(ids),2748),np.float64); np.put_along_axis(Pf,top.astype(np.int64),pn,1)
    exref=float(Pf[np.arange(len(ids)),refc].mean()); exmax=float(Pf.max(1).mean())
    # linear assignment maximizing sum P (expected accuracy)
    ri,ci=lsa(-Pf)
    # ensure rows mapping identity? lsa returns all rows sorted
    ach=top[np.arange(len(ids)).tolist()] if False else None
    ac=ci.astype(np.int32)
    exasg=float(Pf[np.arange(len(ids)),ac].mean())
    changed=int((ac!=refc).sum()); cun=len(np.unique(ac))
    # MAP assignment maximize sum log P? use small eps to avoid log0; P normalized row, zeros issue; skip expensive log
    print(f'{task} {rec}: ref_unique={uniq} exP(ref)={exref:.4f} exP(rowmax)={exmax:.4f} assignment_exP={exasg:.4f} changed_vs_ref={changed} assignment_unique={cun}')
    return changed
for rec in ['mice1_session1','mice1_session2','mice1_session3','mice1_session4','mice2_session1','mice2_session2','mice2_session3','mice2_session4']:
    analyze('T3',rec,z3[rec+'_ids'],z3[rec+'_top'],z3[rec+'_p'],0)
for m in ['mice1','mice2']:
    analyze('T2',m,z2[m+'_ids'],z2[m+'_top'],z2[m+'_p'],0)
