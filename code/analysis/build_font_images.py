from pathlib import Path
import numpy as np, time
from PIL import Image, ImageFont, ImageDraw
from multiprocessing import get_context
F='/work/2026/guotianhang/siclink/assets/fonts/SourceHanSansSC-Regular.otf'
CH0=Path('/work/2026/guotianhang/siclink/assets/fonts/table_chars.txt').read_text().splitlines()
D=Path('/work/2026/guotianhang/siclink/new_dec25/extracted/siclink_competition_files/siclink_chinese_character_decoding_dataset')
OUT=Path('/work/2026/guotianhang/siclink/moranzavdi_repro/work/font_table.npz')
font=None
def render_batch(cs):
    global font
    if font is None: font=ImageFont.truetype(F,1600)
    out=[]
    for c in cs:
        try:
            x,y,r,b=font.getbbox(c)
            tile=Image.new('L',(r-x,b-y))
            ImageDraw.Draw(tile).text((-x,-y),c,font=font,fill=255)
            box=tile.getbbox()
            if box is None: raise ValueError('empty bbox')
            tile=tile.crop(box)
            canvas=Image.new('L',(2000,2000))
            canvas.paste(tile,((2000-tile.width)//2,(2000-tile.height)//2))
            out.append(np.asarray(canvas.resize((500,500),Image.LANCZOS).resize((64,64),Image.LANCZOS)))
        except Exception:
            out.append(None)
    return list(zip(cs,out))
if __name__=='__main__':
    t0=time.time()
    with get_context('spawn').Pool(8) as p:
        parts=p.map(render_batch,[CH0[i:i+64] for i in range(0,len(CH0),64)])
    flat=[x for part in parts for x in part]
    CH=[c for c,a in flat if a is not None]; im=np.stack([a for c,a in flat if a is not None])
    print('rendered',len(im),'of',len(flat),'; skipped',[(c, len(CH0)) for c,a in flat if a is None][:20],flush=True)
    pics=np.load(D/'train/pictures.npz')['images']
    mp={(r.tobytes()) for r in pics}
    is_train=np.array([r.tobytes() in mp for r in im]); print('matching training exactly',is_train.sum(),'of',len(pics),'time',time.time()-t0,flush=True)
    np.savez(OUT, chars=np.array(CH),images=im,is_train=is_train)
    print('saved',OUT,flush=True)
