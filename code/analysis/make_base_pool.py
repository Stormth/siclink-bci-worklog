import numpy as np
from pathlib import Path
W=Path('/work/2026/guotianhang/siclink/moranzavdi_repro/work'); D=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/siclink_chinese_character_decoding_dataset')
pics=np.load(D/'train/pictures.npz')['images'].astype('u1')
z=np.load(W/'font_table.npz',allow_pickle=True); fimg=z['images'].astype('u1')
seen={r.tobytes() for r in pics}
keep=np.array([r.tobytes() not in seen for r in fimg])
font=fimg[keep]
images=np.concatenate([pics,font]); kind=np.concatenate([np.zeros(len(pics),'u1'),np.ones(len(font),'u1')])
print('sizes',len(pics),len(font),len(images),'dup',len(fimg)-len(font))
np.savez(W/'pool.npz',images=images,kind=kind)
