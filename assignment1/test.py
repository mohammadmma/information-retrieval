import os
import re
import math
from collections import Counter, defaultdict

import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ---------------------------------------------------
# DOWNLOAD NLTK REQUIREMENTS
# ---------------------------------------------------

nltk.download('punkt')

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------

TRAIN_PATH = "Yelp Dataset/train"
TEST_PATH = "Yelp Dataset/test"
STOPWORDS_PATH = "Yelp Dataset/stopwords.txt"

# ---------------------------------------------------
# LOAD STOPWORDS
# ---------------------------------------------------

with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
    stopwords = set(word.strip().lower() for word in f)

# ---------------------------------------------------
# STEMMER
# ---------------------------------------------------

stemmer = PorterStemmer()

# ---------------------------------------------------
# PREPROCESSING FUNCTION
# ---------------------------------------------------

def preprocess(text):

    # lowercase
    text = text.lower()

    # replace numbers with NUM
    text = re.sub(r'\d+(\.\d+)?', ' NUM ', text)

    # tokenize
    tokens = word_tokenize(text)

    cleaned_tokens = []

    for token in tokens:

        # keep alphabetic tokens and NUM
        if not re.match(r'^[a-zA-Z]+$', token) and token != 'NUM':
            continue

        # remove stopwords
        if token in stopwords:
            continue

        # stemming
        token = stemmer.stem(token)

        cleaned_tokens.append(token)

    return cleaned_tokens

# ---------------------------------------------------
# LOAD DOCUMENTS
# ---------------------------------------------------

def load_documents(folder_path):

    documents = {}

    files = os.listdir(folder_path)

    total_files = len(files)

    print(f"\nLoading documents from: {folder_path}")
    print(f"Total files: {total_files}")

    for index, filename in enumerate(files):

        file_path = os.path.join(folder_path, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            tokens = preprocess(text)

            documents[filename] = tokens

        except Exception as e:
            print(f"Error reading {filename}: {e}")

        # progress display
        if (index + 1) % 500 == 0:
            print(f"{index + 1}/{total_files} processed")

    return documents

# ---------------------------------------------------
# COMPUTE TF
# ---------------------------------------------------

def compute_tf(tokens):

    tf_dict = {}

    total_terms = len(tokens)

    term_counts = Counter(tokens)

    for term, count in term_counts.items():

        tf_dict[term] = count / total_terms

    return tf_dict

# ---------------------------------------------------
# COMPUTE DF
# ---------------------------------------------------

def compute_df(documents):

    df = defaultdict(int)

    for tokens in documents.values():

        unique_terms = set(tokens)

        for term in unique_terms:

            df[term] += 1

    return df

# ---------------------------------------------------
# COMPUTE IDF
# ---------------------------------------------------

def compute_idf(df, total_docs):

    idf = {}

    for term, freq in df.items():

        idf[term] = math.log(total_docs / freq)

    return idf

# ---------------------------------------------------
# COMPUTE TF-IDF
# ---------------------------------------------------

def compute_tfidf(documents, idf):

    tfidf_documents = {}

    for doc_name, tokens in documents.items():

        tf = compute_tf(tokens)

        tfidf = {}

        for term, tf_value in tf.items():

            tfidf[term] = tf_value * idf.get(term, 0)

        tfidf_documents[doc_name] = tfidf

    return tfidf_documents

# ---------------------------------------------------
# EXTRACT KEYWORDS
# ---------------------------------------------------

def extract_keywords(tfidf_documents):

    document_keywords = {}

    for doc_name, tfidf_dict in tfidf_documents.items():

        sorted_terms = sorted(
            tfidf_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_k = max(1, int(len(sorted_terms) * 0.10))

        keywords = [
            term for term, score in sorted_terms[:top_k]
        ]

        document_keywords[doc_name] = keywords

    return document_keywords

# ---------------------------------------------------
# BUILD DICTIONARY
# ---------------------------------------------------

def build_dictionary(document_keywords):

    dictionary = set()

    for keywords in document_keywords.values():

        dictionary.update(keywords)

    dictionary = sorted(list(dictionary))

    return dictionary

# ---------------------------------------------------
# BUILD VECTORS
# ---------------------------------------------------

def build_vectors(tfidf_documents, dictionary):

    vectors = {}

    dictionary_index = {
        term: idx for idx, term in enumerate(dictionary)
    }

    vector_size = len(dictionary)

    for doc_name, tfidf_dict in tfidf_documents.items():

        vector = [0.0] * vector_size

        for term, value in tfidf_dict.items():

            if term in dictionary_index:

                idx = dictionary_index[term]

                vector[idx] = value

        vectors[doc_name] = vector

    return vectors

# ---------------------------------------------------
# COSINE SIMILARITY
# ---------------------------------------------------

def cosine_similarity(vec1, vec2):

    dot_product = 0.0

    for a, b in zip(vec1, vec2):

        dot_product += a * b

    norm1 = math.sqrt(sum(x * x for x in vec1))
    norm2 = math.sqrt(sum(x * x for x in vec2))

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)

# ---------------------------------------------------
# RETRIEVAL
# ---------------------------------------------------

def retrieve_documents(
    test_vectors,
    train_vectors,
    top_k=5
):

    results = {}

    total_tests = len(test_vectors)

    print("\nRetrieving similar documents...")

    for idx, (test_doc, test_vector) in enumerate(test_vectors.items()):

        similarities = []

        for train_doc, train_vector in train_vectors.items():

            similarity = cosine_similarity(
                test_vector,
                train_vector
            )

            similarities.append(
                (train_doc, similarity)
            )

        similarities.sort(
            key=lambda x: x[1],
            reverse=True
        )

        results[test_doc] = similarities[:top_k]

        if (idx + 1) % 10 == 0:
            print(f"{idx + 1}/{total_tests} test documents processed")

    return results

# ---------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------

def save_results(results, output_file="results.txt"):

    with open(output_file, "w", encoding="utf-8") as f:

        for test_doc, docs in results.items():

            f.write("=" * 60 + "\n")

            f.write(f"Test Document: {test_doc}\n\n")

            for rank, (doc_name, score) in enumerate(docs, start=1):

                f.write(
                    f"{rank}. {doc_name} ---> Similarity: {score:.4f}\n"
                )

            f.write("\n")

    print(f"\nResults saved in {output_file}")

# ---------------------------------------------------
# MAIN
# ---------------------------------------------------

def main():

    # STEP 1
    print("\nSTEP 1: Loading train documents")
    train_docs = load_documents(TRAIN_PATH)

    # STEP 2
    print("\nSTEP 2: Computing DF")
    df = compute_df(train_docs)

    # STEP 3
    print("\nSTEP 3: Computing IDF")
    idf = compute_idf(df, len(train_docs))

    # STEP 4
    print("\nSTEP 4: Computing TF-IDF for train")
    train_tfidf = compute_tfidf(train_docs, idf)

    # STEP 5
    print("\nSTEP 5: Extracting keywords")
    document_keywords = extract_keywords(train_tfidf)

    # STEP 6
    print("\nSTEP 6: Building dictionary")
    dictionary = build_dictionary(document_keywords)

    print(f"Dictionary size: {len(dictionary)}")

    # STEP 7
    print("\nSTEP 7: Building train vectors")
    train_vectors = build_vectors(
        train_tfidf,
        dictionary
    )

    # STEP 8
    print("\nSTEP 8: Loading test documents")
    test_docs = load_documents(TEST_PATH)

    # STEP 9
    print("\nSTEP 9: Computing TF-IDF for test")
    test_tfidf = compute_tfidf(test_docs, idf)

    # STEP 10
    print("\nSTEP 10: Building test vectors")
    test_vectors = build_vectors(
        test_tfidf,
        dictionary
    )

    # STEP 11
    print("\nSTEP 11: Retrieving documents")
    results = retrieve_documents(
        test_vectors,
        train_vectors,
        top_k=5
    )

    # STEP 12
    print("\nSTEP 12: Saving results")
    save_results(results)

    print("\nDONE")

# ---------------------------------------------------

if __name__ == "__main__":
    main()