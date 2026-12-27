"""Convert raw wiki IDs to dense row numbers and calculate corpus statistics offline."""
import argparse
import bz2
import csv
import gzip
import json
import math
import pickle
from pathlib import Path
import numpy as np

PAIR = np.dtype([('doc','<u4'),('tf','<u4')])

def rows(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf-8') as f:
        yield from f

def prepare(raw, out, pagerank=None, pageviews=None):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((raw/'manifest.json').read_text())
    titles = {}
    for f in sorted((raw/'documents').glob('part-*')):
        for line in rows(f):
            d = json.loads(line); titles[int(d['id'])] = d.get('title') or ''
    if len(titles) != manifest['documents'] or not titles:
        raise ValueError('Incomplete or duplicate document metadata')
    ids = np.array(sorted(titles), dtype=np.uint32); n = len(ids)
    np.save(out/'ids.npy',ids)
    offsets = np.zeros(n+1,dtype=np.uint64)
    with (out/'titles.bin').open('wb') as f:
        for i, doc in enumerate(ids):
            f.write(titles[int(doc)].encode('utf-8')); offsets[i+1] = f.tell()
    np.save(out/'title_offsets.npy', offsets); del titles
    norm2 = np.zeros(n,dtype=np.float64); lengths = np.zeros(n,dtype=np.float32)
    prefix = None
    for field, stems in manifest['fields'].items():
        lex = {}
        for index, stem in enumerate(stems):
            # GCS paths contain prefix/raw/field/...; local copy starts at raw/.
            base = raw/'raw'/field/Path(stem).name
            with base.with_suffix('.pkl').open('rb') as f: old = pickle.load(f)
            newname = f'{field}_{index:04d}.bin'
            with base.with_suffix('.bin').open('rb') as src, (out/newname).open('wb') as dst:
                for term,(offset,df) in sorted(old.items(),key=lambda kv:kv[1][0]):
                    src.seek(offset); data = src.read(df*PAIR.itemsize)
                    if len(data) != df*PAIR.itemsize: raise ValueError(f'Truncated postings: {term}')
                    p = np.frombuffer(data,dtype=PAIR)
                    pos = np.searchsorted(ids,p['doc']); valid = pos < n
                    valid[valid] &= ids[pos[valid]] == p['doc'][valid]
                    if not valid.any(): continue
                    pos = pos[valid]; tf = p['tf'][valid]
                    packed = np.empty(len(pos),dtype=PAIR); packed['doc']=pos; packed['tf']=tf
                    lex[term]=(newname,dst.tell(),len(pos)); dst.write(packed.tobytes())
                    if field=='text':
                        idf=math.log10(n/len(pos)); norm2[pos]+=(tf.astype(np.float64)*idf)**2
                        lengths[pos]+=tf
        with (out/f'{field}_lex.pkl').open('wb') as f: pickle.dump(lex,f,protocol=4)
        print(field, len(lex), 'terms',flush=True)
    np.save(out/'norms.npy',np.sqrt(norm2).astype(np.float32)); np.save(out/'lengths.npy',lengths)
    finish_signals(raw, out, pagerank, pageviews)

def load_ready(raw, out):
    raw, out = Path(raw), Path(out)
    manifest = json.loads((raw/'manifest.json').read_text())
    ids = np.load(out/'ids.npy', mmap_mode='r')
    lengths = np.load(out/'lengths.npy', mmap_mode='r')
    n = manifest['documents']
    assert ids.shape == lengths.shape == (n,)
    assert ids.dtype == np.uint32
    assert np.load(out/'norms.npy', mmap_mode='r').shape == (n,)
    assert np.load(out/'title_offsets.npy', mmap_mode='r').shape == (n+1,)
    assert (out/'titles.bin').is_file()
    for field, stems in manifest['fields'].items():
        assert (out/f'{field}_lex.pkl').is_file()
        for i in range(len(stems)):
            assert (out/f'{field}_{i:04d}.bin').is_file()
    return manifest, ids, lengths

def finish_signals(raw, out, pagerank=None, pageviews=None):
    raw, out = Path(raw), Path(out)
    manifest, ids, lengths = load_ready(raw, out)
    n = len(ids)
    pr = np.zeros(n,dtype=np.float64)
    pv = np.zeros(n,dtype=np.uint64)

    def slot(doc):
        if not 0 <= doc <= 4294967295:
            return None
        i = int(np.searchsorted(ids, np.uint32(doc)))
        return i if i < n and int(ids[i]) == doc else None

    print("Resuming existing index:", n, "documents", flush=True)
    print("Processing PageRank", flush=True)
    if pagerank:
        for path in sorted(Path(pagerank).glob('part-*')):
            for line in rows(path):
                doc,value=line.strip().split(',')[:2]; i=slot(int(doc))
                if i is not None: pr[i]=float(value)
    print("PageRank complete:", np.count_nonzero(pr), flush=True)
    print("Processing PageViews", flush=True)
    if pageviews:
        # Assignment 1 format: English Wikipedia, article ID column 3, views column 5.
        with bz2.open(pageviews,'rt',encoding='utf-8',errors='replace') as f:
            for line in f:
                if not line.startswith('en.wikipedia '): continue
                parts=line.split(' ',5)
                if len(parts)>=5 and parts[2].isdigit() and parts[4].isdigit():
                    i=slot(int(parts[2]))
                    if i is not None: pv[i]+=int(parts[4])
    np.save(out/'pagerank.npy',pr); np.save(out/'pageviews.npy',pv)
    (out/'manifest.json').write_text(json.dumps({'documents':n,'sample_limit':manifest['sample_limit'],'pagerank_loaded':bool(pagerank),'pageviews_loaded':bool(pageviews),'avgdl':float(lengths.mean()),'format':1},indent=2))
    print('Prepared',n,'documents; nonzero PR/PV:',np.count_nonzero(pr),np.count_nonzero(pv))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw',required=True); p.add_argument('--out',required=True); p.add_argument('--pagerank'); p.add_argument('--pageviews'); a=p.parse_args(); prepare(a.raw,a.out,a.pagerank,a.pageviews)
