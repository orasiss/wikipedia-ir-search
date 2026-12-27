#!/usr/bin/env bash
# Run on the dedicated Compute Engine VM, from the repository directory.
set -euo pipefail
: "${INDEX_URI:?Set INDEX_URI to gs://YOUR-PUBLIC-INDEX-BUCKET/serving}"
: "${IR_VERSION:?Set IR_VERSION to the version selected on development queries}"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m nltk.downloader stopwords
mkdir -p index
gcloud storage rsync --recursive "$INDEX_URI" index
export IR_INDEX_DIR="$PWD/index"
.venv/bin/python - <<'PY'
import os,json
from pathlib import Path
from search_frontend import configure
m=json.loads((Path(os.environ['IR_INDEX_DIR'])/'manifest.json').read_text())
assert m['sample_limit'] is None and m['pagerank_loaded'] and m['pageviews_loaded'], 'Not the complete serving index'
e=configure(); assert e.n==m['documents']
print('Full index validated:',e.n)
PY
# One process keeps the large static dictionaries shared; threads service requests.
exec .venv/bin/gunicorn --bind 0.0.0.0:8080 --workers 1 --threads 2 --timeout 45 wsgi:app
