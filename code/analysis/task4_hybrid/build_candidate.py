"""Build a separate 30,800-row candidate. Never contacts Kaggle or edits other archives."""
import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image

BASE_SHA = '4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6'


def records(path):
    with zipfile.ZipFile(path) as z:
        if z.namelist()!=['submission.csv']:
            raise ValueError('Unexpected submission layout')
        with z.open('submission.csv') as f:
            reader=csv.reader(io.TextIOWrapper(f,encoding='ascii',newline=''))
            assert next(reader)==['sample_id','prediction']
            return list(reader)


def decode(x):
    with Image.open(io.BytesIO(base64.b64decode(x,validate=True))) as im:
        assert im.mode=='L' and im.format=='PNG' and im.size==(64,64)
        return np.asarray(im)


def encode(im):
    buf=io.BytesIO()
    Image.fromarray(im).save(buf,'PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def build(a):
    expected=[f'test_task{t}_pic{i}' for t,n in enumerate([2720,5496,21984,600],1) for i in range(n)]
    rows=records(a.base)
    assert [s for s,_ in rows]==expected
    oldsha=hashlib.sha256()
    newsha=hashlib.sha256()
    newimages={}
    frozen=set()
    if a.day28:
        day=records(a.day28)
        assert day[:30200]==rows[:30200] and [s for s,_ in day]==expected
        current=dict(day[30200:])
    for m,path in enumerate([a.mice1,a.mice2],1):
        with np.load(path,allow_pickle=False) as z:
            if 'test' in z:
                assert bool(z['test']) and not bool(z['same'])
            elif not a.day28:
                raise ValueError('An imported prediction needs a matching --day28 archive')
            x=z['images']
            ids=z['ids'].astype(str)
            assert x.shape==(300,64,64) and x.dtype==np.uint8
            assert len(set(ids))==300 and np.all(np.ptp(x,axis=(1,2))>0)
            source=np.load(a.cache/f'f_mice{m}_6.npz',allow_pickle=False)['ids'].astype(str)
            assert np.array_equal(source,ids)
            if 'test' not in z:
                assert all(np.array_equal(decode(current[sid]),im) for sid,im in zip(ids,x))
                frozen.update(ids)
            newimages.update(zip(ids,x))
    assert len(newimages)==600 and set(newimages)==set(expected[30200:])
    outrows=[]
    changed=0
    for sid,raw in rows:
        old=decode(raw)
        oldsha.update(old.tobytes())
        if sid in newimages:
            im=newimages[sid]
            changed+=int(not np.array_equal(old,im))
            raw=current[sid] if sid in frozen else encode(im)
        else:
            im=old
        newsha.update(im.tobytes())
        outrows.append([sid,raw])
    if oldsha.hexdigest()!=BASE_SHA:
        raise ValueError('Base is not the verified 110.87374 archive')
    buf=io.StringIO(newline='')
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(['sample_id','prediction'])
    writer.writerows(outrows)
    info=zipfile.ZipInfo('submission.csv',date_time=(2026,12,27,0,0,0))
    with zipfile.ZipFile(a.out,'x') as z:
        z.writestr(info,buf.getvalue().encode('ascii'),compress_type=zipfile.ZIP_DEFLATED)
    check=records(a.out)
    assert len(check)==30800 and check[:30200]==rows[:30200]
    assert [s for s,_ in check]==expected
    assert all(np.array_equal(decode(x),newimages[s]) for s,x in check[30200:])
    if a.day28:
        changed_vs_day={sid for sid,x in check[30200:] if not np.array_equal(decode(x),decode(current[sid]))}
        assert not changed_vs_day.intersection(frozen)
        print('Rows deliberately frozen vs Day 28',len(frozen),'T4 changed vs Day 28',len(changed_vs_day))
    print('Rows',len(check),'T1-T3 changed',0,'T4 changed vs 110.87374',changed)
    print('Pixel SHA256',newsha.hexdigest())
    print('Archive SHA256',hashlib.sha256(a.out.read_bytes()).hexdigest())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ['base','mice1','mice2','out']:
        ap.add_argument(key,type=Path)
    ap.add_argument('--cache',type=Path,default=Path('../work'))
    ap.add_argument('--day28',type=Path,help='Previous 30800-row candidate to check and preserve imported blocks')
    if not __debug__:
        ap.error('Run without -O so validation assertions are active')
    build(ap.parse_args())
