import json
import os
import re
import math
import numpy as np

# Try importing dense retrieval dependencies
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    HAS_DENSE = True
except ImportError:
    HAS_DENSE = False

class PurePythonTFIDF:
    """Fallback tf-idf vectorizer to compute semantic similarity without external models."""
    def __init__(self, corpus):
        self.corpus = corpus
        self.vocab = {}
        self.idf = {}
        self.doc_vectors = []
        self._build_vocab_and_idf()
        self._build_doc_vectors()

    def _tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def _build_vocab_and_idf(self):
        doc_tokens = [self._tokenize(doc) for doc in self.corpus]
        # Build vocabulary
        vocab_set = set()
        for tokens in doc_tokens:
            vocab_set.update(tokens)
        self.vocab = {term: idx for idx, term in enumerate(sorted(list(vocab_set)))}
        
        # Calculate IDF
        N = len(self.corpus)
        for term, idx in self.vocab.items():
            df = sum(1 for tokens in doc_tokens if term in tokens)
            self.idf[term] = math.log((N + 1) / (df + 1)) + 1.0

    def _vectorize(self, tokens):
        vector = np.zeros(len(self.vocab))
        tf = {}
        for token in tokens:
            if token in self.vocab:
                tf[token] = tf.get(token, 0) + 1
        
        for token, count in tf.items():
            idx = self.vocab[token]
            vector[idx] = count * self.idf[token]
        
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def _build_doc_vectors(self):
        if not self.corpus:
            self.doc_vectors = np.zeros((0, len(self.vocab)), dtype=np.float32)
            return
        for doc in self.corpus:
            tokens = self._tokenize(doc)
            self.doc_vectors.append(self._vectorize(tokens))
        self.doc_vectors = np.array(self.doc_vectors)

    def get_similarities(self, query):
        if len(self.corpus) == 0:
            return np.zeros(0)
        query_tokens = self._tokenize(query)
        query_vec = self._vectorize(query_tokens)
        if np.linalg.norm(query_vec) == 0:
            return np.zeros(len(self.corpus))
        # Cosine similarity
        similarities = np.dot(self.doc_vectors, query_vec)
        return similarities


class HybridRetriever:
    def __init__(self, data_path=None):
        if data_path is None:
            # Default to the data directory in workspace
            data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'guidelines.json')
        
        self.data_path = data_path
        self.documents = []
        self.load_corpus()
        
        # Initialize BM25
        self.init_bm25()
        
        # Initialize Dense Retrieval (FAISS)
        self.dense_available = HAS_DENSE
        self.init_dense()

    def load_corpus(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Corpus file not found at {self.data_path}")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)
        print(f"Loaded {len(self.documents)} medical documents.")

    def tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def init_bm25(self):
        # We implement a robust BM25 directly to avoid strict package import issues on some machines,
        # or we use rank-bm25 if available.
        corpus_texts = [doc['content'] for doc in self.documents]
        tokenized_corpus = [self.tokenize(text) for text in corpus_texts]
        
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.has_rank_bm25 = True
        except ImportError:
            # Simple fallback BM25 implementation if library not available
            self.has_rank_bm25 = False
            self._build_custom_bm25(tokenized_corpus)

    def _build_custom_bm25(self, tokenized_corpus):
        self.corpus_size = len(tokenized_corpus)
        self.avgdl = (sum(len(x) for x in tokenized_corpus) / self.corpus_size) if self.corpus_size > 0 else 1.0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        
        # Calculate term frequencies and document lengths
        for doc in tokenized_corpus:
            frequencies = {}
            for word in doc:
                frequencies[word] = frequencies.get(word, 0) + 1
            self.doc_freqs.append(frequencies)
            self.doc_len.append(len(doc))
            
        # Calculate IDF
        nd = {}
        for frequencies in self.doc_freqs:
            for word in frequencies:
                nd[word] = nd.get(word, 0) + 1
        
        for word, freq in nd.items():
            self.idf[word] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)

    def get_custom_bm25_scores(self, query_tokens, k1=1.5, b=0.75):
        scores = np.zeros(self.corpus_size)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for index in range(self.corpus_size):
            doc_len = self.doc_len[index]
            frequencies = self.doc_freqs[index]
            for token in query_tokens:
                if token in frequencies:
                    freq = frequencies[token]
                    idf = self.idf.get(token, 0.0)
                    scores[index] += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (doc_len / avgdl)))
        return scores

    def init_dense(self):
        corpus_texts = [doc['content'] for doc in self.documents]
        if self.dense_available and corpus_texts:
            try:
                print("Initializing FAISS dense retrieval...")
                # Prefer cached local model first to avoid slow/failing network calls on offline startup
                try:
                    self.model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
                except Exception:
                    self.model = SentenceTransformer('all-MiniLM-L6-v2')
                embeddings = self.model.encode(
                    corpus_texts, show_progress_bar=False, normalize_embeddings=True
                )
                embeddings = np.asarray(embeddings, dtype='float32')
                dimension = embeddings.shape[1]
                
                # Build cosine-similarity FAISS index (inner product on unit-normalized vectors)
                self.index = faiss.IndexFlatIP(dimension)
                self.index.add(embeddings)
            except Exception as e:
                print(f"Error initializing FAISS: {e}. Falling back to TF-IDF.")
                self.dense_available = False
                self.tfidf = PurePythonTFIDF(corpus_texts)
        else:
            if not self.dense_available:
                print("FAISS/SentenceTransformer not available. Using pure Python TF-IDF fallback.")
            self.dense_available = False
            self.tfidf = PurePythonTFIDF(corpus_texts)

    def retrieve(self, query, top_k=5, alpha=0.5):
        """
        Perform hybrid retrieval combining lexical (BM25) and dense (FAISS/TF-IDF) search.
        Score = alpha * DenseScore + (1 - alpha) * LexicalScore
        """
        if not self.documents:
            return []

        # 1. Lexical Search (BM25)
        query_tokens = self.tokenize(query)
        if self.has_rank_bm25:
            bm25_scores = np.array(self.bm25.get_scores(query_tokens))
        else:
            bm25_scores = self.get_custom_bm25_scores(query_tokens)
            
        # Normalize BM25 scores to [0, 1]
        bm25_max = np.max(bm25_scores)
        bm25_min = np.min(bm25_scores)
        if bm25_max > bm25_min:
            normalized_bm25 = (bm25_scores - bm25_min) / (bm25_max - bm25_min)
        else:
            normalized_bm25 = np.zeros(len(self.documents))

        # 2. Dense Semantic Search
        if self.dense_available:
            query_emb = self.model.encode(
                [query], show_progress_bar=False, normalize_embeddings=True
            ).astype('float32')
            similarities, indices = self.index.search(query_emb, len(self.documents))
            
            # Reconstruct cosine similarity scores aligned with document index order
            dense_scores = np.zeros(len(self.documents))
            for idx, sim in zip(indices[0], similarities[0]):
                if idx >= 0:
                    dense_scores[idx] = float(sim)
        else:
            dense_scores = self.tfidf.get_similarities(query)

        # Normalize dense scores to [0, 1]
        dense_max = np.max(dense_scores)
        dense_min = np.min(dense_scores)
        if dense_max > dense_min:
            normalized_dense = (dense_scores - dense_min) / (dense_max - dense_min)
        else:
            normalized_dense = np.zeros(len(self.documents))

        # 3. Hybrid Combination
        hybrid_scores = alpha * normalized_dense + (1 - alpha) * normalized_bm25
        
        # Sort documents
        sorted_indices = np.argsort(hybrid_scores)[::-1]
        
        results = []
        for i in range(min(top_k, len(self.documents))):
            idx = sorted_indices[i]
            doc = self.documents[idx].copy()
            doc['lexical_score'] = float(bm25_scores[idx])
            doc['dense_score'] = float(dense_scores[idx])
            doc['hybrid_score'] = float(hybrid_scores[idx])
            results.append(doc)
            
        return results

if __name__ == "__main__":
    # Self-test code
    retriever = HybridRetriever()
    test_results = retriever.retrieve("blood pressure target under 80 years old", top_k=2)
    print("Test Retrieval:")
    for doc in test_results:
        print(f"- [{doc['id']}] {doc['title']} (Score: {doc['hybrid_score']:.4f})")
