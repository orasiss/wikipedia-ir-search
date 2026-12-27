"""The exact unstemmed tokenizer from Assignment 3 (GCP)."""
import re
from collections import Counter
from functools import lru_cache

RE_WORD = re.compile(r"[\#\@\w](['\-]?\w){2,24}", re.UNICODE)
CORPUS_STOPWORDS = set("category references also external links may first see history people one two part thumb including second following many however would became".split())

@lru_cache(maxsize=1)
def stop_words():
    return frozenset(['a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'also', 'am', 'an', 'and', 'any', 'are', 'aren', "aren't", 'as', 'at', 'be', 'became', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'category', 'couldn', "couldn't", 'd', 'did', 'didn', "didn't", 'do', 'does', 'doesn', "doesn't", 'doing', 'don', "don't", 'down', 'during', 'each', 'external', 'few', 'first', 'following', 'for', 'from', 'further', 'had', 'hadn', "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven', "haven't", 'having', 'he', "he'd", "he'll", "he's", 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'history', 'how', 'however', 'i', "i'd", "i'll", "i'm", "i've", 'if', 'in', 'including', 'into', 'is', 'isn', "isn't", 'it', "it'd", "it'll", "it's", 'its', 'itself', 'just', 'links', 'll', 'm', 'ma', 'many', 'may', 'me', 'mightn', "mightn't", 'more', 'most', 'mustn', "mustn't", 'my', 'myself', 'needn', "needn't", 'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'one', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'part', 'people', 're', 'references', 's', 'same', 'second', 'see', 'shan', "shan't", 'she', "she'd", "she'll", "she's", 'should', "should've", 'shouldn', "shouldn't", 'so', 'some', 'such', 't', 'than', 'that', "that'll", 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', "they'd", "they'll", "they're", "they've", 'this', 'those', 'through', 'thumb', 'to', 'too', 'two', 'under', 'until', 'up', 've', 'very', 'was', 'wasn', "wasn't", 'we', "we'd", "we'll", "we're", "we've", 'were', 'weren', "weren't", 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'won', "won't", 'would', 'wouldn', "wouldn't", 'y', 'you', "you'd", "you'll", "you're", "you've", 'your', 'yours', 'yourself', 'yourselves'])

def tokens(text, sw=None):
    sw = stop_words() if sw is None else sw
    return [m.group() for m in RE_WORD.finditer((text or '').lower()) if m.group() not in sw]

def counts(text, sw=None):
    return Counter(tokens(text, sw))
