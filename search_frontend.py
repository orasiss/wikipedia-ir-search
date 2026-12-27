"""Six endpoints specified in the staff's Flask skeleton."""
import os
from flask import Flask, request, jsonify
from engine import SearchEngine, VERSIONS

app=Flask(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR']=False
engine=None
VERSION=os.environ.get('IR_VERSION','hybrid')

def configure(directory=None, version=None):
    global engine, VERSION
    if version is not None: VERSION=version
    if VERSION not in VERSIONS: raise ValueError('Invalid IR_VERSION')
    engine=SearchEngine(directory or os.environ.get('IR_INDEX_DIR','index'))
    return engine

def get_engine():
    if engine is None: raise RuntimeError('Call configure before serving')
    return engine

@app.get('/search')
def search():
    return jsonify(get_engine().rank(request.args.get('query',''),VERSION))

@app.get('/search_body')
def search_body():
    return jsonify(get_engine().body(request.args.get('query','')))

@app.get('/search_title')
def search_title():
    return jsonify(get_engine().binary('title',request.args.get('query','')))

@app.get('/search_anchor')
def search_anchor():
    return jsonify(get_engine().binary('anchor',request.args.get('query','')))

def signal(field):
    ids=request.get_json(silent=True)
    if not isinstance(ids,list): return jsonify({'error':'Expected a JSON list of Wikipedia IDs'}),400
    values=get_engine().signal(ids,field)
    cast=float if field=='pagerank' else int
    return jsonify([cast(v) for v in values])

@app.post('/get_pagerank')
def get_pagerank(): return signal('pagerank')

@app.post('/get_pageview')
def get_pageview(): return signal('pageviews')

@app.get('/health')
def health(): return jsonify({'ready':engine is not None,'version':VERSION,'index':get_engine().manifest})

def run(**options):
    if engine is None: configure()
    app.run(**options)

if __name__=='__main__': run(host='0.0.0.0',port=8080,debug=False,use_reloader=False)
