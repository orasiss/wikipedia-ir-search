import bz2
import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict,Counter
import numpy as np
from tokenizer import counts
from prepare_index import prepare, PAIR
from engine import SearchEngine, VERSIONS
from evaluate import metrics, splits
from build_index import article_postings

DOCS=[(10,'Solar system','solar solar planet'),(20,'Planet Earth','planet earth earth'),(30,'Solar eclipse','solar eclipse'),(40,'Ocean','water ocean')]

def fixture(root):
    raw=root/'rawdata'; (raw/'documents').mkdir(parents=True)
    with (raw/'documents'/'part-0').open('w') as f:
        for doc,title,text in DOCS: f.write(json.dumps({'id':doc,'title':title})+'\n')
    fields={}
    for field in ('text','title','anchor'):
        base=raw/'raw'/field; base.mkdir(parents=True); stem=base/'0000-0'; lex={}; post=defaultdict(dict)
        data=[(10,'solar solar planet'),(20,'planet earth'),(30,'eclipse solar solar'),(999,'solar')] if field=='anchor' else [(d,t if field=='title' else b) for d,t,b in DOCS]
        for d,text in data:
            for term,tf in counts(text).items(): post[term][d]=tf
        with stem.with_suffix('.bin').open('wb') as f:
            for term,docs in sorted(post.items()):
                arr=np.array(sorted(docs.items()),dtype=PAIR); lex[term]=(f.tell(),len(arr)); f.write(arr.tobytes())
        stem.with_suffix('.pkl').write_bytes(pickle.dumps(lex)); fields[field]=[f'prefix/raw/{field}/0000-0']
    (raw/'manifest.json').write_text(json.dumps({'documents':4,'sample_limit':4,'fields':fields}))
    pr=root/'pr'; pr.mkdir(); (pr/'part-0').write_text('10,0.5\n20,0.25\n30,0.1\n999,0.2\n')
    pv=root/'views.bz2'; pv.write_bytes(bz2.compress(b'en.wikipedia Title 10 user 7 other\nen.wikipedia Title 10 user 8 other\nen.wikipedia Title 20 user 2 other\nfr.wikipedia Title 10 user 500 other\n'))
    prepare(raw,root/'index',pr,pv)
    return SearchEngine(root/'index')

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch=patch('tokenizer.stop_words',return_value=frozenset({'the','and'})); cls.patch.start()
        cls.tmp=tempfile.TemporaryDirectory(); cls.engine=fixture(Path(cls.tmp.name))
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup(); cls.patch.stop()
    def test_binary_distinct(self):
        self.assertEqual(self.engine.binary('title','solar solar system'),[('10','Solar system'),('30','Solar eclipse')])
    def test_anchor_destination(self):
        self.assertEqual([x[0] for x in self.engine.binary('anchor','solar eclipse')],['30','10'])
    def test_cosine_reference(self):
        q=Counter({'solar':1,'planet':1}); data=[counts(t) for _,_,t in DOCS]; terms=set().union(*data)
        idf={t:math.log10(len(data)/sum(t in d for d in data)) for t in terms}
        v=lambda c:np.array([c[t]*idf[t] for t in sorted(terms)])
        expected=[np.dot(v(q),v(d))/(np.linalg.norm(v(q))*np.linalg.norm(v(d))) for d in data]
        np.testing.assert_allclose(self.engine.cosine_scores(list(q)),expected,rtol=1e-6,atol=1e-7)
    def test_views_and_pr(self):
        self.assertEqual(self.engine.signal([10,'20',999,10],'pageviews'),[15,2,0,15])
        self.assertEqual(self.engine.signal([30,10,999],'pagerank'),[.1,.5,0])
    def test_versions(self):
        for v in VERSIONS:
            res=self.engine.rank('solar system',v); self.assertTrue(res); self.assertEqual(len(res),len(set(x[0] for x in res)))
            self.assertEqual(self.engine.rank('the and',v),[]); self.assertEqual(self.engine.rank('zzzzzz',v),[])
    def test_metric_staff(self):
        self.assertEqual(metrics(range(50),range(30))['quality'],.857)
        self.assertEqual(metrics(range(50),range(10))['quality'],.5)
    def test_split(self):
        s=splits({str(i):[] for i in range(30)}); self.assertEqual(len(s['dev']),20); self.assertEqual(len(s['holdout']),10); self.assertFalse(set(s['dev'])&set(s['holdout']))
    def test_anchor_index(self):
        from types import SimpleNamespace
        r=SimpleNamespace(id=10,anchor_text=[(20,'solar solar'),(30,'solar')]); self.assertEqual(list(article_postings(r,'anchor',set())),[(('solar',20),2),(('solar',30),1)])

if __name__=='__main__': unittest.main()
