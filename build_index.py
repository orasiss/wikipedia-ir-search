"""Offline Spark indexing. Run on a Dataproc cluster, not on the serving VM."""
import argparse
import hashlib
import itertools
import json
import os
import pickle
import struct
import tempfile
from tokenizer import counts


def shard(term, n):
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=5).digest(), 'big') % n

def article_postings(row, field, sw):
    if field == 'anchor':
        # Each incoming link contributes text to its DESTINATION article.
        for dest, text in row.anchor_text or []:
            if dest is not None:
                for term, tf in counts(text, sw).items():
                    yield ((term, int(dest)), tf)
    else:
        for term, tf in counts(row[field], sw).items():
            yield ((term, int(row.id)), tf)

def write_partition(pid, records, bucket, prefix, field):
    from google.cloud import storage
    from pyspark import TaskContext
    b = storage.Client().bucket(bucket)
    attempt = TaskContext.get().taskAttemptId()
    stem = f'{prefix}/raw/{field}/{pid:04d}-{attempt}'
    lex = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'postings.bin')
        with open(path, 'wb') as f:
            for term, rows in itertools.groupby(records, key=lambda kv: kv[0][0]):
                offset = f.tell()
                df = 0
                buf = bytearray()
                for (_, doc), tf in rows:
                    buf.extend(struct.pack('<II', doc, tf))
                    df += 1
                    if len(buf) >= 1024*1024:
                        f.write(buf); buf.clear()
                f.write(buf)
                lex[term] = (offset, df)
        b.blob(stem+'.bin').upload_from_filename(path)
        b.blob(stem+'.pkl').upload_from_string(pickle.dumps(lex, protocol=4))
    yield stem

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='Parquet glob, e.g. gs://BUCKET/multistream*.parquet')
    p.add_argument('--bucket', required=True)
    p.add_argument('--prefix', default='ir_final_v1')
    p.add_argument('--shards', type=int, default=256)
    p.add_argument('--limit', type=int, help='Small development corpus ONLY; never use for final deployment')
    a = p.parse_args()
    from pyspark.sql import SparkSession
    from pyspark import StorageLevel
    from google.cloud import storage
    spark = SparkSession.builder.appName('Wikipedia IR final index').getOrCreate()
    from tokenizer import stop_words
    sw = spark.sparkContext.broadcast(stop_words())
    df = spark.read.parquet(a.source).select('id','title','text','anchor_text')
    if a.limit: df = df.limit(a.limit)
    df = df.persist(StorageLevel.DISK_ONLY)
    total = df.count()
    root = f'gs://{a.bucket}/{a.prefix}'
    df.select('id','title').write.mode('overwrite').option('compression','gzip').json(root+'/documents')
    manifest = {'documents':total, 'sample_limit':a.limit, 'fields':{}, 'format':1}
    for field in ('text','title','anchor'):
        source = df.select('id','anchor_text' if field=='anchor' else field).rdd
        # Aggregate repeated incoming anchor terms and sort by (term, wiki_id).
        pairs = source.flatMap(lambda row: article_postings(row, field, sw.value))
        combined = pairs.reduceByKey(lambda x,y:x+y, numPartitions=a.shards,
                                     partitionFunc=lambda key:shard(key[0],a.shards))
        ordered = combined.repartitionAndSortWithinPartitions(a.shards, lambda key:shard(key[0],a.shards))
        stems = ordered.mapPartitionsWithIndex(lambda i, it: write_partition(i,it,a.bucket,a.prefix,field)).collect()
        manifest['fields'][field] = sorted(stems)
        print(field, 'shards:', len(stems), flush=True)
    storage.Client().bucket(a.bucket).blob(a.prefix+'/manifest.json').upload_from_string(json.dumps(manifest, indent=2))
    df.unpersist()
    print('Indexed',total,'articles')
    spark.stop()

if __name__ == '__main__': main()
