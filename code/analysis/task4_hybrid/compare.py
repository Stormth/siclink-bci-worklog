"""Paired comparison by held-out glyph, preserving the dependence between mice."""
import argparse
from pathlib import Path
import numpy as np

HELD = np.random.default_rng(9).permutation(2748)[:343]
FOLDS = np.array_split(np.random.default_rng(3).permutation(343),5)


def load(path):
    with np.load(path,allow_pickle=False) as d:
        if 'test' in d and d['test']:
            raise ValueError("Only compare validation artifacts")
        if 'same' in d and d['same']:
            raise ValueError("Same-set calibration is a separate diagnostic")
        assert np.array_equal(d["ids"],HELD)
        scores = d["ocf"]
        assert scores.shape == (343,) and np.all(np.isfinite(scores))
        return scores


def summary(name,x,b):
    diff = x - b
    ci = np.percentile(np.random.default_rng(31).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5])
    print(f'{name:<34} {x.mean():.4f}  {diff.mean():+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]',
          'wins', int((diff>0).sum()), 'folds', ' '.join(f'{diff[ix].mean():+.2f}' for ix in FOLDS))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs',nargs='+',help='Paths with {mouse} or comma separated mice1,mice2 files. First pair is the baseline.')
    a=ap.parse_args()
    for i,fmt in enumerate(a.pairs):
        names = fmt.split(',') if ',' in fmt else [fmt.format(mouse='mice'+str(j)) for j in (1,2)]
        assert len(names)==2
        vals = np.stack([load(Path(n)) for n in names])
        if i==0:
            baseline = vals
        print(fmt)
        for j in range(2):
            summary(f'mice{j+1}',vals[j],baseline[j])
        summary('both',vals.mean(0),baseline.mean(0))


if __name__=='__main__':
    main()
