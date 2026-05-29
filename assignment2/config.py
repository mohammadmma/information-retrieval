# Preprocessing settings
PREPROCESSING_CONFIG = {
    'lowercase': True,
    'remove_punctuation': True,
    'remove_numbers': False,  # Keep numbers by default
    'min_token_length': 2,
    'normalization_method': 'stemming',  # 'stemming', 'lemmatization', or None
}

# TF-IDF settings
TFIDF_CONFIG = {
    'tf_method': 'log_norm',     # 'raw', 'log_norm', 'boolean'
    'idf_smoothing': True,       # Add 1 to df to avoid division by zero
    'top_k_keywords': 10,        # Number of keywords to extract per document
}

# Paths
DATA_PATHS = {
    'raw_train': 'data/raw/train',
    'raw_test': 'data/raw/test',
    'processed': 'data/processed',
}

# lets focus on toknizer module. why you didn't use nltk? isn't a good approach for this usecase?
# i also wonder how these all would work together and iterate on all the train text files and did the preprocess on the whole documents

# you mentioned that pipeline depends on abstraction not on the concrete implementation, but i can't figure out where is the abstraction?