"""
embeddings.py — SecondBrain AI
Generates and stores semantic vector embeddings for all indexed files.
Uses Sentence Transformers (all-MiniLM-L6-v2) for fast local embeddings.
Embeddings are persisted to disk so they survive restarts.
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Path to save all embeddings
EMBEDDINGS_FILE = "secondbrain_embeddings.npy"
METADATA_FILE = "secondbrain_metadata.json"

# Model name — lightweight and fast for local use
MODEL_NAME = "all-MiniLM-L6-v2"

# Global model instance (loaded once, reused)
_model = None


def get_model() -> SentenceTransformer:
    """
    Load and cache the Sentence Transformer model.
    Downloads on first run (~90 MB), then loads from local cache.
    """
    global _model
    if _model is None:
        print(f"[Embeddings] Loading model: {MODEL_NAME} ...")
        _model = SentenceTransformer(MODEL_NAME)
        print("[Embeddings] Model loaded.")
    return _model


def generate_embedding(text: str) -> np.ndarray:
    """
    Convert a string of text into a dense vector embedding.
    Returns a 1D numpy array of shape (384,) for MiniLM.
    """
    model = get_model()
    # Truncate very long text to avoid memory issues
    text = text[:5000] if len(text) > 5000 else text
    if not text.strip():
        # Return a zero vector for empty content
        return np.zeros(384, dtype=np.float32)
    embedding = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return embedding.astype(np.float32)


def generate_embeddings_batch(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts in one batch (faster).
    Returns a 2D numpy array of shape (N, 384).
    """
    model = get_model()
    # Truncate each text and replace empty strings
    cleaned = [(t[:5000] if t else " ") for t in texts]
    embeddings = model.encode(
        cleaned,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32,
    )
    return embeddings.astype(np.float32)


# ── Persistence ───────────────────────────────────────────────────────────────

def load_index() -> tuple[list[dict], np.ndarray | None]:
    """
    Load the saved metadata list and embeddings array from disk.
    Returns (metadata_list, embeddings_array) or ([], None) if not found.
    """
    metadata = []
    embeddings = None

    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            print(f"[Embeddings] Loaded {len(metadata)} indexed files from cache.")
        except Exception as e:
            print(f"[Embeddings] Failed to load metadata: {e}")

    if os.path.exists(EMBEDDINGS_FILE):
        try:
            embeddings = np.load(EMBEDDINGS_FILE)
            print(f"[Embeddings] Loaded embeddings array: {embeddings.shape}")
        except Exception as e:
            print(f"[Embeddings] Failed to load embeddings: {e}")
            embeddings = None

    return metadata, embeddings


def save_index(metadata: list[dict], embeddings: np.ndarray):
    """
    Save the metadata list and embeddings array to disk.
    Called after indexing completes so results persist across sessions.
    """
    try:
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        np.save(EMBEDDINGS_FILE, embeddings)
        print(f"[Embeddings] Saved index: {len(metadata)} files.")
    except Exception as e:
        print(f"[Embeddings] Failed to save index: {e}")


def add_to_index(
    existing_metadata: list[dict],
    existing_embeddings: np.ndarray | None,
    new_metadata: list[dict],
    new_embeddings: np.ndarray,
) -> tuple[list[dict], np.ndarray]:
    """
    Merge new entries into the existing index.
    Replaces entries for files that already exist (by path).
    """
    # Build a lookup of existing entries by file path
    path_to_idx = {m["path"]: i for i, m in enumerate(existing_metadata)}

    # Start from existing data
    combined_meta = list(existing_metadata)
    combined_emb = (
        list(existing_embeddings) if existing_embeddings is not None else []
    )

    for i, new_meta in enumerate(new_metadata):
        path = new_meta["path"]
        if path in path_to_idx:
            # Update existing entry
            idx = path_to_idx[path]
            combined_meta[idx] = new_meta
            combined_emb[idx] = new_embeddings[i]
        else:
            # Append new entry
            combined_meta.append(new_meta)
            combined_emb.append(new_embeddings[i])

    return combined_meta, np.array(combined_emb, dtype=np.float32)
