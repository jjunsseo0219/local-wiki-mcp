import os
import sys
import numpy as np
import urllib.request
import json

# Local EmbeddingGemma 2 1024-dimensional embedding model (Offline, 0 API calls)
_local_model = None
_local_reranker = None

def get_embedding_model():
    """
    Returns the embedding model instance.
    Defaults to 100% offline local EmbeddingGemma 2 (1024-dim).
    Falls back to GeminiEmbeddingWrapper only if local model is unavailable.
    """
    global _local_model
    if _local_model is None:
        if os.environ.get("USE_GEMINI_EMBEDDING") == "1":
            _local_model = GeminiEmbeddingWrapper()
        else:
            try:
                import logging
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "transformers"):
                    logging.getLogger(noisy).setLevel(logging.WARNING)
                import torch
                from sentence_transformers import SentenceTransformer
                device = os.environ.get("EMBEDDING_DEVICE", "cpu")
                model_name = os.environ.get("LOCAL_EMBEDDING_MODEL", "google/embeddinggemma-2")
                _local_model = SentenceTransformer(model_name, device=device)
            except Exception as e:
                import logging
                logging.warning(f"Local EmbeddingGemma load failed ({e}), falling back to GeminiEmbeddingWrapper.")
                _local_model = GeminiEmbeddingWrapper()
    return _local_model

class GeminiEmbeddingWrapper:
    """
    High-speed 1024-dimensional embedding wrapper with batchEmbedContents support.
    Uses requests.Session with connection pooling (Keep-Alive) for minimal latency.
    Zero local GPU/memory footprint, zero process crashes.
    """
    def __init__(self):
        self._session = None

    def _get_session(self):
        if self._session is None:
            try:
                import requests
                self._session = requests.Session()
                adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10, max_retries=2)
                self._session.mount('https://', adapter)
            except Exception:
                self._session = False
        return self._session

    def encode(self, sentences, convert_to_numpy=True, batch_size=32, **kwargs):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            if isinstance(sentences, str):
                return np.zeros(1024, dtype=np.float32) if convert_to_numpy else [0.0] * 1024
            else:
                return np.zeros((len(sentences), 1024), dtype=np.float32) if convert_to_numpy else [[0.0] * 1024 for _ in sentences]

        if isinstance(sentences, str):
            sentences = [sentences]
            is_single = True
        else:
            is_single = False

        all_vectors = []
        batch_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents?key={api_key}"
        session = self._get_session()
        
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            reqs = []
            for s in batch:
                clean_text = s.strip() if s and s.strip() else "공백"
                reqs.append({
                    "model": "models/gemini-embedding-2",
                    "content": {"parts": [{"text": clean_text[:4000]}]},
                    "outputDimensionality": 1024
                })
            
            payload = {"requests": reqs}
            
            success = False
            if session:
                try:
                    resp = session.post(batch_url, json=payload, timeout=15)
                    if resp.status_code == 200:
                        data = resp.json()
                        embs = data.get("embeddings", [])
                        for e in embs:
                            vals = e.get("values", [])
                            if len(vals) < 1024:
                                vals = vals + [0.0] * (1024 - len(vals))
                            all_vectors.append(vals[:1024])
                        success = True
                except Exception:
                    pass

            if not success:
                try:
                    payload_bytes = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(batch_url, data=payload_bytes, headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        embs = data.get("embeddings", [])
                        for e in embs:
                            vals = e.get("values", [])
                            if len(vals) < 1024:
                                vals = vals + [0.0] * (1024 - len(vals))
                            all_vectors.append(vals[:1024])
                except Exception:
                    # Single fallback
                    for s in batch:
                        all_vectors.append(_get_single_gemini_vector(s, api_key, session))

        if is_single:
            res = all_vectors[0]
            return np.array(res, dtype=np.float32) if convert_to_numpy else res
        else:
            return np.array(all_vectors, dtype=np.float32) if convert_to_numpy else all_vectors

def _get_single_gemini_vector(text: str, api_key: str, session=None):
    if not text or not text.strip():
        return [0.0] * 1024
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent?key={api_key}"
    payload = {
        "model": "models/gemini-embedding-2",
        "content": {"parts": [{"text": text[:4000]}]},
        "outputDimensionality": 1024
    }
    if session:
        try:
            resp = session.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                vals = resp.json().get("embedding", {}).get("values", [])
                return vals[:1024] if len(vals) >= 1024 else vals + [0.0] * (1024 - len(vals))
        except Exception:
            pass
    try:
        payload_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=payload_bytes, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            vals = data.get("embedding", {}).get("values", [])
            return vals[:1024] if len(vals) >= 1024 else vals + [0.0] * (1024 - len(vals))
    except Exception:
        return [0.0] * 1024

def get_inbox_embedding_vector(text: str):
    """Encodes text to a 1024-dim list."""
    if not text or not text.strip():
        return [0.0] * 1024
    model = get_embedding_model()
    vec = model.encode(text, convert_to_numpy=True)
    return vec.tolist() if hasattr(vec, "tolist") else list(vec)
