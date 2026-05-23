from sklearn.feature_extraction.text import CountVectorizer

def bag_of_words(text):
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform([text])

    vocab = vectorizer.get_feature_names_out()
    vector = X.toarray()[0]

    return vocab, vector