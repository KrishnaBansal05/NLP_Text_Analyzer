from nltk.util import ngrams
from collections import Counter
import nltk

def generate_ngrams(text, n=2):
    tokens = nltk.word_tokenize(text.lower())
    n_grams = list(ngrams(tokens, n))

    return Counter(n_grams).most_common(10)