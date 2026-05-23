import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    steps = {}

    # Tokenization
    tokens = word_tokenize(text)
    steps['tokens'] = tokens

    # Lowercasing
    lower_tokens = [word.lower() for word in tokens]
    steps['lowercase'] = lower_tokens

    # Stopword removal
    filtered = [word for word in lower_tokens if word.isalnum() and word not in stop_words]
    steps['stopwords_removed'] = filtered

    # Lemmatization
    lemmatized = [lemmatizer.lemmatize(word) for word in filtered]
    steps['lemmatized'] = lemmatized

    return steps