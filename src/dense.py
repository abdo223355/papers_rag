"""
Dense (semantic) search with a free Hugging Face embedding model on the CPU.

1. The embedding model turns every text into a vector (a list of numbers)
   so that texts with similar MEANING get vectors pointing in similar directions.
2. We compare the question vector with every chunk vector using cosine similarity:

       cos(a, b) = (a . b) / (|a| * |b|)
       a . b = a1*b1 + a2*b2 + ... + an*bn        (dot product)
       |a|   = sqrt(a1^2 + a2^2 + ... + an^2)      (length of the vector)

   1 = same direction (very similar), 0 = unrelated.
3. Highest cosine = best chunk.

Embeddings are saved to disk (cache), so each text is embedded only once.
"""
import hashlib
import math
import os

import numpy as np

from src import config

_loaded_models = {}


def load_model(model_name):
    if model_name not in _loaded_models:
        from sentence_transformers import SentenceTransformer
        print("Loading embedding model:", model_name, "(first time downloads it)")
        _loaded_models[model_name] = SentenceTransformer(model_name, device="cpu")
    return _loaded_models[model_name]


def add_prefix(model_name, texts, kind):
    """The e5 models were trained with 'query: ' and 'passage: ' in front of the text."""
    if "e5" not in model_name:
        return texts
    prefixed = []
    for text in texts:
        prefixed.append(kind + ": " + text)
    return prefixed


def embed_texts(model_name, texts, kind):
    """kind is 'query' or 'passage'. Returns a numpy array, one row per text."""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    key_source = model_name + "|" + kind + "|" + "\n".join(texts)
    key = hashlib.sha1(key_source.encode("utf-8")).hexdigest()
    cache_path = os.path.join(config.CACHE_DIR, "emb_" + key + ".npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    model = load_model(model_name)
    vectors = model.encode(add_prefix(model_name, texts, kind),
                           batch_size=16, show_progress_bar=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    np.save(cache_path, vectors)
    return vectors


def cosine_similarity(vector_a, vector_b):
    dot = float(np.dot(vector_a, vector_b))
    length_a = math.sqrt(float(np.dot(vector_a, vector_a)))
    length_b = math.sqrt(float(np.dot(vector_b, vector_b)))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)


class DenseIndex:
    def __init__(self, chunks, model_name):
        self.model_name = model_name
        self.chunk_ids = []
        texts = []
        for chunk in chunks:
            self.chunk_ids.append(chunk["chunk_id"])
            texts.append(chunk["text"])
        self.chunk_vectors = embed_texts(model_name, texts, "passage")

    def search_with_vector(self, query_vector, top_n=config.TOP_N):
        results = []
        for index in range(len(self.chunk_ids)):
            score = cosine_similarity(query_vector, self.chunk_vectors[index])
            results.append((self.chunk_ids[index], score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_n]

    def search(self, query, top_n=config.TOP_N):
        query_vector = embed_texts(self.model_name, [query], "query")[0]
        return self.search_with_vector(query_vector, top_n)
