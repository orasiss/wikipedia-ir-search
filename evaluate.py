"""Reproduce staff metrics and compare versions on a fixed development/holdout split."""
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path


def metrics(truth,pred):
    truth=set(map(str,truth)); pred=list(map(str,pred))
    def precision(k):
        p=pred[:k]; return round(sum(x in truth for x in p)/len(p),3) if p else 0.
    def recall(k): return round(sum(x in truth for x in pred[:k])/len(truth),3) if truth else 1.
    def harmonic(a,b): return round(2/(1/a+1/b),3) if a and b else 0.
    seen=0; ps=[]
    for i,x in enumerate(pred[:10],1):
        if x in truth: seen+=1; ps.append(seen/i)
    # Staff's notebook divides AP by the number of retrieved relevant results.
    return {'ap10_staff':round(sum(ps)/len(ps),3) if ps else 0.,
            'ap10_standard':sum(ps)/min(10,len(truth)) if truth else 0.,
            'p5':precision(5),'f1_30':harmonic(precision(30),recall(30)),
            'quality':harmonic(precision(5),harmonic(precision(30),recall(30)))}

def splits(queries):
    keys=sorted(queries); random.Random(207974213).shuffle(keys)
    return {'dev':keys[:20],'holdout':keys[20:]}

def summarize(rows):
    result={}
    for version in sorted({r['version'] for r in rows}):
        group=[r for r in rows if r['version']==version]
        result[version]={k:statistics.mean(r[k] for r in group) for k in ('ap10_staff','ap10_standard','p5','f1_30','quality','seconds')}
        result[version]['max_seconds']=max(r['seconds'] for r in group)
        result[version]['timeouts']=sum(bool(r['error']) or r['seconds']>35 for r in group)
    return result

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--index'); g.add_argument('--url'); p.add_argument('--version',default='hybrid'); p.add_argument('--split',choices=['dev','holdout','all'],default='dev'); p.add_argument('--queries',default='queries_train.json'); p.add_argument('--out',required=True); a=p.parse_args()
    queries=json.loads(Path(a.queries).read_text()); split=splits(queries); keys=list(queries) if a.split=='all' else split[a.split]
    if a.index:
        from engine import SearchEngine,VERSIONS
        e=SearchEngine(a.index); versions=VERSIONS; manifest=e.manifest
        get=lambda q,v:e.rank(q,v)
    else:
        import requests
        base=a.url.rstrip('/'); versions=(a.version,)
        health=requests.get(base+'/health',timeout=35); health.raise_for_status(); info=health.json(); manifest=info['index']
        if info['version']!=a.version: raise ValueError('Requested version does not match deployed version')
        def get(q,v):
            r=requests.get(base+'/search',params={'query':q},timeout=35); r.raise_for_status(); return r.json()
    rows=[]
    for v in versions:
        for q in keys:
            t=time.perf_counter(); error=''
            try: res=get(q,v)
            except Exception as ex: res=[]; error=str(ex)
            sec=time.perf_counter()-t; ids=[x[0] for x in res]
            rows.append({'version':v,'query':q,'seconds':sec,'error':error,**metrics(queries[q],ids),'top10':[{'id':str(i),'title':title,'relevant':str(i) in set(map(str,queries[q]))} for i,title in res[:10]]})
        print(v,summarize(rows)[v],flush=True)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'split':a.split,'mode':'local' if a.index else 'http','index':manifest,'summary':summarize(rows),'rows':rows},indent=2,ensure_ascii=False))
    with out.with_suffix('.csv').open('w',newline='') as f:
        keys=[k for k in rows[0] if k!='top10']; w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
