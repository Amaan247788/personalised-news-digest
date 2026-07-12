import pickle

# Check random_forest_model.pickle
with open('random_forest_model.pickle', 'rb') as f:
    model = pickle.load(f)
print(f"[DEBUG] random_forest_model.pickle expects {model.n_features_in_} features.")

# Check specialized_classifiers.pickle
with open('specialized_classifiers.pickle', 'rb') as f:
    specialized = pickle.load(f)
print(f"[DEBUG] specialized_classifiers.pickle expects {specialized.n_features_in_} features.") 