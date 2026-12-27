import sys, numpy as np, time
from pathlib import Path
ROOT=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/participant_package_en')
sys.path.insert(0,str(ROOT))
from src.dataloader import load_blocks, load_images
from src.ocf.score import score
D=ROOT.parent/'siclink_chinese_character_decoding_dataset'
imgs=load_images(D); masks=(imgs>=128).astype(np.float32)
sb=[b for b in load_blocks(D,split='train') if b.session=='session6']
def ocf(pred,targ,gpu='cuda:0'):
    return float(np.asarray(score(pred.astype(np.float32),targ.astype(np.float32),device=gpu,batch_size=64)).mean())
for block in sb:
    m=block.mouse; print('====',m,flush=True); t0=time.time()
    counts=np.log1p(block.counts(bin_ms=50).astype(np.float32))
    targets=block.targets.astype(np.int32)
    rng=np.random.default_rng(2026+(0 if m=='mice1' else 100)); perm=rng.permutation(2748); val=perm[:300]; tr=perm[300:]
    def cm(chars):
        return np.array([counts[targets==c].mean(0) for c in chars],np.float32)
    Ytr=cm(tr); Yva=cm(val)
    # use raw grayscale images normalized
    M=imgs[tr].reshape(len(tr),-1).astype(np.float32)/255.0
    mean_img=M.mean(0)
    Mc=M-mean_img
    # SVD
    U,S,Vt=np.linalg.svd(Mc, full_matrices=False)
    ymean=Ytr.mean(0); Yc=Ytr-ymean; Yv=Yva-ymean
    print('svd done',time.time()-t0,flush=True)
    for K in [64,256,512,1024]:
        A=U[:,:K]*S[:K]              # scores of training images
        V=Vt[:K]                         # K x 4096
        # ridge mapping response -> image PCs; alpha relative to trace(Yc^T Yc)/D
        G=Yc.T@Yc
        base=np.trace(G)/G.shape[0]
        for a in [0.01,0.03,0.1,0.3,1.0,3.0]:
            # solve (G + alpha*base I) R = Yc.T @ A
            R=np.linalg.solve(G + a*base*np.eye(G.shape[0],dtype=np.float32), Yc.T@A)
            phat=Yv@R
            xhat=(mean_img + phat@V).reshape(300,64,64).clip(0,1)
            mse=float(((xhat-masks[val])**2).mean())
            print(f'{m} K={K} a={a:g} mse={mse:.5f} range={xhat.min():.3f}-{xhat.max():.3f}',flush=True)
            # only OCF for chosen subset below
            if a==0.1 or a==1.0:
                o1=ocf(xhat,masks[val]); o2=ocf((xhat>=0.5).astype('float32'),masks[val])
                print(f' OCF K={K} a={a:g} soft={o1:.4f} bin={o2:.4f}',flush=True)
    print('done',m,time.time()-t0,flush=True)
