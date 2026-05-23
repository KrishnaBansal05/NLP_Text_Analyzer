from modules.preprocessing import preprocess_text
from modules.keyword_extraction import extract_keywords
from modules.ner import extract_entities
from modules.sentiment import analyze_sentiment
from modules.ngrams import generate_ngrams
from modules.bow import bag_of_words

text = "Elon Musk visited India in 2024 and discussed AI innovation."

# Preprocessing
steps = preprocess_text(text)
print("Tokens:", steps['tokens'])
print("Lemmatized:", steps['lemmatized'])

# Keywords
print("\nKeywords:", extract_keywords(text))

# NER
print("\nEntities:", extract_entities(text))

# Sentiment
sentiment, score = analyze_sentiment(text)
print("\nSentiment:", sentiment, score)

# N-grams
print("\nBigrams:", generate_ngrams(text, 2))

# BoW
vocab, vector = bag_of_words(text)
print("\nVocabulary:", vocab)
print("Vector:", vector)