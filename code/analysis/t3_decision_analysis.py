import numpy as np, json
from pathlib import Path
P=Path('/work/2026/guotianhang/siclink/new_dec25/public_task4/four_tasks_data')
R=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/siclink_chinese_character_decoding_dataset')
ref=np.load(P/'reference.npz')['character']
S=np.load(P/'similarity.npy').astype(np.float32)
print('S',S.shape,S.dtype, 'diag means',S.diagonal()[:5])
order=[f'test_{t}_pic{i}' for t,n in (('task1',2720),('task2',5496),('task3',21984),('task4',600)) for i in range(n)]
idx={sid:i for i,sid in enumerate(order)}
z=np.load(P/'order_answers_task3.npz')
stats=[]
for rec in ['mice1_session1','mice1_session2','mice1_session3','mice1_session4','mice2_session1','mice2_session2','mice2_session3','mice2_session4']:
    ids=z[rec+'_ids'].astype(str); top=z[rec+'_top'].astype(np.int64); p=z[rec+'_p'].astype(np.float32)
    rows=np.array([idx[i] for i in ids]); refc=ref[rows].astype(np.int64)
    # normalize p
    ps=p.sum(1); print(rec,'p sum min/mean',ps.min(),ps.mean(), 'maxp',p.max(1).min(),p.max(1).mean())
    pn=p/ps[:,None]
    # positions of reference among top? if missing, note
    has=np.array([(top[i]==refc[i]).any() for i in range(len(ids))])
    print('ref in top64',has.mean(),'argmax P equals ref',float((top[np.arange(len(ids)),p.argmax(1)]==refc).mean()),'maxp>0.5',float((p.max(1)>0.5).mean()))
    # expected OCF of current ref and mb-all: for rows where ref maybe not in top -> use only top P
    exp_ref=np.einsum('ij,ij->i', S[refc][:, top].reshape(len(ids),-1).reshape(len(ids),64) if False else np.zeros((len(ids),64)), np.zeros((len(ids),64))) if False else None
    # compute per row expected OCF for all top candidates (needs loop maybe)
    # Use only candidate choices from top 64 (mbr always picks among top64)
    # E[i,j] = sum_c pn[i,c]*S[top[i,j], top[i,c]]
    E=np.einsum('ij,icj->icj' if False else 'ij,ij->i', pn, pn) if False else None
    # do block: scores cand x candidates
    pred_mbr=np.empty(len(ids),dtype=np.int64); ecur=[]; ebest=[]
    for a in range(0,len(ids),256):
        b=min(len(ids),a+256); T=top[a:b]; Q=pn[a:b]
        M=np.einsum('ic,jc->ij?',Q,Q) if False else None
        # E shape [b-a,64,64]: candidate submitted j vs true c
        E=np.einsum('jc,ijc->ij',Q, S[np.ix_(T.ravel(),T.ravel())].reshape(b-a,64,b-a,64).transpose(0,2,1,3).reshape(b-a,64,64)) if False else None
        # simpler: for each j, S[T[:,j]][:, T] dot Q: np.einsum('ijc,ic->ij')
        Ssub = S[T[:,:,None], T[:,None,:]]  # (n,64,64)
        E=np.einsum('ijc,ic->ij', Ssub, Q)
        pred_mbr[a:b]=T[np.arange(b-a),E.argmax(1)]
        ecur.append(np.sum(Q*np.take_along_axis(Ssub, refc[a:b,None,None].repeat(64,1)*0, 1),axis=1)) if False else None
    # current expected OCF evaluate E for ref if in top; else use refas cand impossible => skip
    # compute mbr improvement: expected E at mbr minus expected E at chosen (if chosen in top)
    # recompute chosen exp with tensor: select char=ref but may not be top
    # instead evaluate all with MBR; and counts changed
    ch=pred_mbr!=refc
    print('  mbr changes',ch.sum(),f'{ch.mean():.3f}', 'mbr==argmax', (pred_mbr==top[np.arange(len(ids)),p.argmax(1)]).mean())
    stats.append((rec,int(ch.sum()),float(ch.mean()),float(has.mean()),float((p.max(1)>0.5).mean())))
print('total mbr changes',sum(x[1] for x in stats))
