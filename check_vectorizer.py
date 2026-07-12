import pickle

with open('tfidf_vectorizer.pickle', 'rb') as f:
    vectorizer = pickle.load(f)
print(f"[DEBUG] tfidf_vectorizer.pickle expects {len(vectorizer.get_feature_names_out())} features.") 