# Wikipedia Search Engine

An information retrieval project over 6,348,910 English
Wikipedia articles.

## Project structure

- build_index.py: Distributed index construction using PySpark.
- tokenizer.py: Tokenization and stopword removal.
- prepare_index.py: Document statistics and index preparation.
- engine.py: Retrieval and document ranking.
- search_frontend.py: Flask search API.
- evaluate.py: Retrieval quality and runtime evaluation.
- tests/: Unit tests.
- deploy_vm.sh: GCP deployment.
- make_submission.py: Experiment reporting.

## Ranking methods

The engine supports TF-IDF cosine similarity, BM25,
title and anchor matching, phrase matching, PageRank,
and pageview-based ranking.

## Running locally

Install the dependencies:

    pip install -r requirements.txt

Run the unit tests:

    python -m unittest discover -s tests -v

Run the search service with a prepared index:

    IR_INDEX_DIR=index python search_frontend.py

## Evaluation

The supplied training queries are divided into development
and holdout sets. Ranking methods are compared using AP@10,
precision, F1, retrieval quality and runtime.

The Wikipedia dataset and training queries are supplied
separately by the course staff.
