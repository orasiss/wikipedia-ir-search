"""Local retrieval. Only static index files are opened; no query-result cache."""
from collections import Counter
import json
import math
import mmap
from pathlib import Path
import pickle
import numpy as np
from tokenizer import tokens, RE_WORD
from prepare_index import PAIR

VERSIONS = ('cosine','bm25','hybrid','phrase','popularity')

def top_indices(scores, limit):
    found = np.flatnonzero(scores > 0)
    if limit is not None and len(found)>limit:
        vals=scores[found]; threshold=np.partition(vals,len(vals)-limit)[len(vals)-limit]
        above=found[vals>threshold]; tied=found[vals==threshold][:limit-len(above)]
        found=np.concatenate((above,tied))
    return found[np.lexsort((found,-scores[found]))]

class SearchEngine:
    def __init__(self, directory):
        self.root=Path(directory)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        for name in ('ids','title_offsets','norms','lengths','pagerank','pageviews'):
            setattr(self,name,np.load(self.root/f'{name}.npy',mmap_mode='r'))
        self.n=len(self.ids); self.avgdl=max(1.,self.manifest['avgdl'])
        self._title_handle=(self.root/'titles.bin').open('rb')
        self._titles=mmap.mmap(self._title_handle.fileno(),0,access=mmap.ACCESS_READ)
        self.lex={}; self.maps={}
        for field in ('text','title','anchor'):
            with (self.root/f'{field}_lex.pkl').open('rb') as f: self.lex[field]=pickle.load(f)
            for name in {x[0] for x in self.lex[field].values()}:
                self.maps[name]=np.memmap(self.root/name,dtype=PAIR,mode='r')
        # Validate tokenizer availability during startup, not on the first query.
        tokens('startup')

    def title(self,i):
        return self._titles[int(self.title_offsets[i]):int(self.title_offsets[i+1])].decode('utf-8')

    def results(self,indices):
        # Staff relevance judgments store Wikipedia IDs as strings.
        return [(str(self.ids[i]),self.title(i)) for i in indices]

    def postings(self,field,term):
        location=self.lex[field].get(term)
        if location is None: return None
        name,offset,df=location; start=offset//PAIR.itemsize
        return self.maps[name][start:start+df]

    def binary_scores(self,field,terms):
        scores=np.zeros(self.n,dtype=np.float32)
        for term in set(terms):
            p=self.postings(field,term)
            if p is not None: scores[p['doc']]+=1
        return scores

    def binary(self,field,query):
        return self.results(top_indices(self.binary_scores(field,tokens(query)),None))

    def cosine_scores(self,terms):
        scores=np.zeros(self.n,dtype=np.float32); qnorm2=0.
        for term,qtf in Counter(terms).items():
            p=self.postings('text',term)
            if p is None: continue
            idf=math.log10(self.n/len(p)); qw=qtf*idf; qnorm2+=qw*qw
            scores[p['doc']]+=p['tf'].astype(np.float32)*(idf*qw)
        if qnorm2:
            candidates=np.flatnonzero(scores>0)
            scores[candidates]/=np.maximum(self.norms[candidates]*math.sqrt(qnorm2),1e-20)
        return scores

    def body(self,query):
        return self.results(top_indices(self.cosine_scores(tokens(query)),100))

    def bm25_scores(self,field,terms):
        scores=np.zeros(self.n,dtype=np.float32); k1=1.2; b=.75
        for term,qtf in Counter(terms).items():
            p=self.postings(field,term)
            if p is None: continue
            d=p['doc']; tf=p['tf'].astype(np.float32); df=len(p)
            idf=math.log1p((self.n-df+.5)/(df+.5))
            denom=(k1*(1-b+b*self.lengths[d]/self.avgdl)) if field=='text' else k1
            scores[d]+=idf*(tf*(k1+1)/(tf+denom))*(1+math.log(qtf))
        return scores

    def rank(self,query,version='hybrid'):
        if version not in VERSIONS: raise ValueError('Unknown ranking version')
        terms=tokens(query)
        if not terms: return []
        if version=='cosine': return self.body(query)
        body=self.bm25_scores('text',terms)
        if version=='bm25': return self.results(top_indices(body,100))
        # Saturating each field prevents very long anchor texts from dominating.
        title=self.bm25_scores('title',terms); anchor=self.bm25_scores('anchor',terms)
        count=self.binary_scores('title',terms)
        scores=body+1.9*title+0.7*anchor+2.5*count/max(1,len(set(terms)))
        candidates=top_indices(scores,400)
        if version=='hybrid': return self.results(candidates[:100])
        # Re-rank a bounded candidate set. Token-based matching is punctuation robust.
        sub=scores[candidates].astype(np.float64)
        phrase=' '.join(m.group() for m in RE_WORD.finditer(query.lower()))
        for j,i in enumerate(candidates):
            normalized=' '.join(m.group() for m in RE_WORD.finditer(self.title(i).lower()))
            if phrase and normalized==phrase: sub[j]+=8
            elif phrase and ' '+phrase+' ' in ' '+normalized+' ': sub[j]+=4
        if version=='popularity':
            # A bounded prior, only for documents with lexical evidence.
            sub+=.35*np.log1p(self.pageviews[candidates].astype(np.float64))
            pr=self.pagerank[candidates]; median=float(np.median(self.pagerank[candidates])) if len(candidates) else 0.
            sub+=.5*np.minimum(5,np.log1p(pr/max(median,1e-12)))
        order=np.lexsort((candidates,-sub))[:100]
        return self.results(candidates[order])

    def signal(self,ids,field):
        arr=getattr(self,field); out=[]
        for doc in ids:
            try: doc=int(doc)
            except (ValueError,TypeError): out.append(0); continue
            if not 0<=doc<=np.iinfo(np.uint32).max: out.append(0); continue
            pos=int(np.searchsorted(self.ids,doc))
            out.append(arr[pos].item() if pos<self.n and self.ids[pos]==doc else 0)
        return out
