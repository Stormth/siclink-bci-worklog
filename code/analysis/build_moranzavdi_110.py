import numpy as np, csv, base64, io, zipfile, hashlib
from pathlib import Path
from PIL import Image
base=Path('/work/2026/guotianhang/siclink/new_dec25')
ours=base/'public_task4/four_tasks_data'
comp=base/'extracted/siclink_competition_files/siclink_chinese_character_decoding_dataset'
pics=np.load(comp/'train/pictures.npz',allow_pickle=False)['images'].astype(np.uint8)
glyph=np.uint8(pics>=128)*255
z=np.load(ours/'answers_task1.npz',allow_pickle=False); gallery=z['images'].astype(np.uint8)
z4=np.load(ours/'answers_task4.npz',allow_pickle=False); ids4=z4['ids'].astype(str); img4=z4['images'].astype(np.uint8)
ref=np.load(ours/'reference.npz',allow_pickle=False)['character'].astype(int)
assert ref.shape==(30200,) and (ref[:2720]<340).all() and (ref[2720:]<2748).all()
order=[f"test_{t}_pic{i}" for t,n in (('task1',2720),('task2',5496),('task3',21984),('task4',600)) for i in range(n)]
assert len(order)==30800 and len(set(ids4))==600
imgs={}
for k,sid in enumerate(order[:2720]): imgs[sid]=gallery[ref[k]]
for k,sid in enumerate(order[2720:30200],2720): imgs[sid]=glyph[ref[k]]
for sid,im in zip(ids4,img4): imgs[str(sid)]=im
assert len(imgs)==30800 and all(im.shape==(64,64) and im.dtype==np.uint8 for im in imgs.values())
# write csv+zip
out=base/'public_task4/submission_moranzavdi_110.zip'; csv_path=base/'public_task4/submission_moranzavdi_110.csv'
sha=hashlib.sha256()
with open(csv_path,'w',newline='') as f:
 w=csv.writer(f); w.writerow(['sample_id','prediction'])
 for sid in order:
  im=imgs[sid]; sha.update(im.tobytes())
  b=io.BytesIO(); Image.fromarray(im,'L').save(b,format='PNG')
  w.writerow([sid,base64.b64encode(b.getvalue()).decode('ascii')])
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as zf: zf.write(csv_path,arcname='submission.csv')
print('size',out.stat().st_size,'pixel_sha',sha.hexdigest())
# compare with reference formula
same=np.mean([imgs[sid]==(gallery if k<2720 else glyph)[ref[k]] for k,sid in enumerate(order[:30200])])
print('same_as_reference',same,'rows',len(order))
