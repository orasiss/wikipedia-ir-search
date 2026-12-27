# English Wikipedia Search Engine — IR Final Project

This repository is a working implementation candidate, not a completed GCP deployment. The uploaded Assignment 3 notebook recorded 6,348,910 articles and produced an older body index and PageRank. Its body vocabulary was filtered at df > 50, so we rebuild the three indexes without that filter to preserve rare entities. The earlier PageRank CSV can be reused if still available and based on the same corpus.

## Files

| File | Purpose |
|---|---|
| `build_index.py` | Distributed full-corpus term/document counting and binary index construction with PySpark |
| `tokenizer.py` | Staff's Assignment 3 GCP regex and stopwords, shared by indexing and retrieval |
| `prepare_index.py` | Offline remapping to compact IDs, document norms, lengths, titles, PageRank and pageviews |
| `engine.py` | Local memory-mapped retrieval: cosine, binary title/anchor, BM25 and hybrid ranking |
| `search_frontend.py`, `wsgi.py` | Flask endpoints and Gunicorn entrypoint |
| `evaluate.py` | Staff metrics, fixed 20/10 split, per-query results and timing |
| `make_submission.py` | PDF report and four-slide PPTX generator from actual experiments and analysis |
| `deploy_vm.sh` | Install, download static index, validate and run server on GCP VM |
| `tests/test_engine.py` | Small deterministic tests for indexing, scores, signals, and metrics |

## 1. Reuse your GCP setup

Your prior notebook used `ir-assignment3-515910-data` (data bucket), `ir-assignment3-515910` (project) and `us-central1`. Check that they still exist; do not assume access or spend money without checking billing. Use a Dataproc cluster with enough worker disk for shuffle. Upload this repo to the cluster master. On that master:

```bash
python -m pip install -r requirements-build.txt
python -m nltk.downloader stopwords
export DATA_BUCKET=ir-assignment3-515910-data
export RAW_PREFIX=ir_final_v1
# Check inputs first:
gcloud storage ls "gs://$DATA_BUCKET/multistream*.parquet"
gcloud storage ls "gs://$DATA_BUCKET/pr/part-*"
# Optional small smoke run (distinct prefix; NEVER serve this as final):
spark-submit --py-files tokenizer.py build_index.py --source "gs://$DATA_BUCKET/multistream*.parquet" --bucket "$DATA_BUCKET" --prefix ir_smoke --limit 10000
# Full run, no limit:
spark-submit --py-files tokenizer.py build_index.py --source "gs://$DATA_BUCKET/multistream*.parquet" --bucket "$DATA_BUCKET" --prefix "$RAW_PREFIX"
```

The cluster Python environment must provide `google-cloud-storage` on workers. The stopword set is broadcast from the driver, so workers need no NLTK data download. If the master and worker Python environments differ, install the package through your cluster initialization action. Use a fresh raw prefix for a new run. The manifest identifies only successful Spark task outputs. Do not mix manifests or sources. The full run may require substantial storage and compute; no performance/cost estimate is claimed.

## 2. Prepare the serving index

Run on a Linux machine with authenticated GCP CLI, sufficient disk (raw and serving copies coexist) and RAM. A temporary high-memory VM is sensible; measure actual usage before choosing the permanent serving VM. The staff's e2-micro example is not suitable for this complete index. `gcloud storage du` shows actual raw size; allow additional space for the serving copy, pageviews file, temporary files and OS. Use a separate public index bucket for submission rather than exposing your private data bucket.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-report.txt
python -m nltk.downloader stopwords
mkdir -p rawdata pr
gcloud storage rsync --recursive "gs://$DATA_BUCKET/$RAW_PREFIX" rawdata
gcloud storage rsync --recursive "gs://$DATA_BUCKET/pr" pr
# If PageRank is missing, rerun Assignment 3 graph generation/PageRank for this exact corpus.
wget -c https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/pageviews-202108-user.bz2
python prepare_index.py --raw rawdata --out index --pagerank pr --pageviews pageviews-202108-user.bz2
python -m unittest discover -s tests -v
```

Verify `index/manifest.json`, corpus count, nonzero PR/PV counts, and a few IDs against the prior data. Pageview parsing follows Assignment 1's English user-view format, summing duplicate IDs. The body index uses raw TF times `log10(N/df)`; normalizing TF by each document's length produces the same cosine because the document-wide scale cancels. No vocabulary pruning. Anchor postings are assigned to linked targets, not the pages containing the links. Nonarticle targets are removed during preparation.

## 3. Experiments — do not use the holdout to tune

```bash
python evaluate.py --index index --split dev --out results/dev.json
```

Read the development results (quality, AP, average and maximum time); choose a version balancing speed and quality, considering all minimum requirements. The five preset variants are fixed starting points, not claimed optimal weights. If tuning weights, record every change and rerun development only. Once the ranking is frozen:

```bash
python evaluate.py --index index --split holdout --out results/holdout.json
```

Staff `average_precision` divides by the number of retrieved relevant results, not total relevant results; we report both the staff variant and conventional AP@10. IDs are returned as strings to match the supplied judgments. Ties are deterministic. The evaluation never feeds relevance judgments into the search engine.

## 4. Publish static files and deploy

Create a dedicated bucket with an available name and verify that institutional policy permits public object access. Replace placeholders with your actual values. `gcloud storage buckets add-iam-policy-binding` may be blocked by public-access-prevention; resolve this legitimately before submission. Do not publish credentials or the source dump.

```bash
export PROJECT=ir-assignment3-515910
export PUBLIC_BUCKET=YOUR_UNIQUE_PUBLIC_INDEX_BUCKET
gcloud storage buckets create "gs://$PUBLIC_BUCKET" --project="$PROJECT" --location=us-central1 --uniform-bucket-level-access
gcloud storage rsync --recursive index "gs://$PUBLIC_BUCKET/serving"
gcloud storage buckets add-iam-policy-binding "gs://$PUBLIC_BUCKET" --member=allUsers --role=roles/storage.objectViewer
```

Follow the supplied staff Compute Engine instructions to reserve a static external IP, create a firewall rule for TCP 8080 and provision an Ubuntu/Debian VM. Use a machine with measured adequate RAM and disk (the lexicons are loaded in memory and postings are mapped from local disk). Install `python3-venv` and the Cloud SDK. Clone the public GitHub repo onto the VM, then run:

```bash
export INDEX_URI="gs://$PUBLIC_BUCKET/serving"
export IR_VERSION=hybrid  # REPLACE with the actual development-selected version
nohup ./deploy_vm.sh > frontend.log 2>&1 &
```

For reboot resilience use a systemd service (see `gcp_service.example`). Check `http://EXTERNAL_IP:8080/health` from another machine and test all six routes. Keep the server available throughout **January 6, 2027 12:00 to January 8, 2027 12:00**, Israel time. Do not delete the VM before testing ends. Monitor costs, disk space and logs. Do not expose Flask debug mode. Index files must remain unchanged while the server runs.

```bash
export URL=http://YOUR_EXTERNAL_IP:8080
curl "$URL/health"
curl --get "$URL/search" --data-urlencode 'query=Mount Everest climbing expeditions'
curl --get "$URL/search_body" --data-urlencode 'query=solar system'
curl --get "$URL/search_title" --data-urlencode 'query=solar system'
curl --get "$URL/search_anchor" --data-urlencode 'query=solar system'
curl -H 'Content-Type: application/json' -d '[10,20,30]' "$URL/get_pagerank"
curl -H 'Content-Type: application/json' -d '[10,20,30]' "$URL/get_pageview"
python evaluate.py --url "$URL" --version "$IR_VERSION" --split all --out results/http.json
```

Run the evaluation from outside the serving VM for end-to-end HTTP timings. If any query exceeds 35 seconds or fails, diagnose before submission. Aim for a mean under 1 second. Evaluate the five required methods separately with varied queries, including high-frequency terms, rare terms, and empty input; `/search_title` and `/search_anchor` must return all results.

## 5. Finish the report and presentation

Inspect the best and weakest holdout rows for the selected version in `results/holdout.json`. Write your actual analysis in `good.txt` and `poor.txt` (English, concise): what each result contributed, why the weak query failed, the main failure mode, and a specific improvement. Unjudged documents are not necessarily irrelevant. Supply your real IDs/emails, public repo, bucket and URL. The following produces graphs, PDF report (5 intended main pages plus file inventory appendix) and a four-slide PowerPoint. Check actual rendered pagination, readability and links before submitting. Long titles/analysis may require manual layout edits to keep the main report at six pages or fewer.

```bash
pip install -r requirements-report.txt
python make_submission.py --dev results/dev.json --holdout results/holdout.json --http results/http.json --index index --version "$IR_VERSION" --students '207974213, YOUR_EMAIL; PARTNER_ID, PARTNER_EMAIL' --repo 'https://github.com/YOUR_ACCOUNT/YOUR_REPO' --bucket "gs://$PUBLIC_BUCKET/serving" --url "$URL" --good-analysis good.txt --poor-analysis poor.txt --out submission
```

Upload only the required actual report and presentation according to Moodle instructions. Provide the working public URL as required. The generated appendix lists every serving index file, with size in MiB. If raw or additional index artifacts are also retained in the public bucket, include those as well. The exact submission mechanism for the URL/presentation must be confirmed in Moodle. Do not submit placeholders or example results.

## Local verification and limitations

Eight unit tests passed here against a four-document synthetic fixture; Python files compiled. The local runtime lacks Flask, PySpark, GCP authentication and the NLTK corpus, so tests inject a small test stopword set. Spark execution, full-corpus timings, HTTP integration, deployment and the quality score have NOT been verified here. Run the above workflow and inspect real output. No scores are fabricated. No query-result caching is used; static metadata and operating-system file caching are permitted by the intended architecture. The grading rubric is comparative and a perfect mark cannot be guaranteed.
