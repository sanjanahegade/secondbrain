"""
ai_search.py — SecondBrain AI
Core semantic search engine.
Handles:
  - Natural language queries via cosine similarity
  - Date-based queries (today, yesterday, specific dates)
  - Short-form type queries (pdf, txt, py, photo/image)
  - Ranked results with relevance scores
"""

import os
import re
import numpy as np
from datetime import datetime, timedelta
from embeddings import generate_embedding

# ── Type shortcut keywords ────────────────────────────────────────────────────

TYPE_SHORTCUTS = {
    # Images
    "photo":  [".jpg", ".jpeg", ".png"],
    "photos": [".jpg", ".jpeg", ".png"],
    "image":  [".jpg", ".jpeg", ".png"],
    "images": [".jpg", ".jpeg", ".png"],
    "img":    [".jpg", ".jpeg", ".png"],
    "pho":    [".jpg", ".jpeg", ".png"],
    "png":    [".png"],
    "jpg":    [".jpg", ".jpeg"],
    "jpeg":   [".jpg", ".jpeg"],
    # Documents
    "pdf":    [".pdf"],
    "pdfs":   [".pdf"],
    # Text
    "txt":    [".txt"],
    "text":   [".txt"],
    "note":   [".txt"],
    "notes":  [".txt"],
    # Code
    "py":     [".py"],
    "python": [".py"],
    "code":   [".py"],
    "script": [".py"],
}

# ── Date parsing helpers ──────────────────────────────────────────────────────

def parse_date_query(query: str) -> datetime | None:
    """
    Detect and parse date references in a query string.
    Supports:
      - "today", "yesterday"
      - Day numbers: "14", "on 14"
      - Full dates: "05-05-2026", "2026-05-05", "05/05/2026"
    Returns a datetime object or None if no date found.
    """
    q = query.lower().strip()
    today = datetime.today()

    if "today" in q:
        return today
    if "yesterday" in q:
        return today - timedelta(days=1)

    # Full date formats: DD-MM-YYYY, YYYY-MM-DD, DD/MM/YYYY
    date_patterns = [
        r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b",  # DD-MM-YYYY or DD/MM/YYYY
        r"\b(\d{4})[/-](\d{2})[/-](\d{2})\b",  # YYYY-MM-DD
    ]
    for pattern in date_patterns:
        match = re.search(pattern, q)
        if match:
            groups = match.groups()
            try:
                if len(groups[0]) == 4:
                    # YYYY-MM-DD
                    return datetime(int(groups[0]), int(groups[1]), int(groups[2]))
                else:
                    # DD-MM-YYYY
                    return datetime(int(groups[2]), int(groups[1]), int(groups[0]))
            except ValueError:
                pass

    # Bare day number: "14" means the 14th of current month
    day_match = re.fullmatch(r"\d{1,2}", q.strip())
    if day_match:
        day = int(q.strip())
        try:
            return datetime(today.year, today.month, day)
        except ValueError:
            pass

    return None


# ── Type filter helper ────────────────────────────────────────────────────────

def get_type_filter(query: str) -> list[str] | None:
    """
    Check if the query is a short type shortcut (e.g. "pdf", "pho").
    Returns a list of extensions to filter by, or None for no filter.
    """
    q = query.lower().strip()
    return TYPE_SHORTCUTS.get(q, None)


# ── Cosine similarity ─────────────────────────────────────────────────────────

def cosine_similarity_batch(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a query vector and all rows in a matrix.
    Returns a 1D array of similarity scores in [-1, 1].
    """
    # Normalize query vector
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)

    # Normalize each row of the matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    matrix_norm = matrix / norms

    # Dot product = cosine similarity for unit vectors
    scores = matrix_norm @ query_norm
    return scores


# ── Main search function ──────────────────────────────────────────────────────

def search(
    query: str,
    metadata: list[dict],
    embeddings: np.ndarray,
    top_k: int = 20,
) -> list[dict]:
    """
    Main search function. Handles all query types and returns ranked results.

    Parameters:
        query      — the user's search string
        metadata   — list of file metadata dicts (from embeddings.load_index)
        embeddings — numpy array of shape (N, 384)
        top_k      — maximum number of results to return

    Returns:
        List of result dicts with keys: path, filename, score, modified_date, extension
    """
    if not metadata or embeddings is None or len(embeddings) == 0:
        return []

    query = query.strip()
    results = []

    # ── 1. Date-based query ───────────────────────────────────────────────────
    date_target = parse_date_query(query)
    if date_target:
        for meta in metadata:
            file_date_str = meta.get("modified_date", "")
            try:
                file_date = datetime.strptime(file_date_str, "%Y-%m-%d")
                if (
                    file_date.day == date_target.day
                    and file_date.month == date_target.month
                    and file_date.year == date_target.year
                ):
                    results.append({
                        "path": meta["path"],
                        "filename": meta["filename"],
                        "score": 1.0,  # Date match = perfect score
                        "modified_date": meta["modified_date"],
                        "extension": meta["extension"],
                        "match_type": "date",
                    })
            except Exception:
                pass
        return results[:top_k]

    # ── 2. Type shortcut query ────────────────────────────────────────────────
    type_filter = get_type_filter(query)
    if type_filter:
        for meta in metadata:
            if meta["extension"] in type_filter:
                results.append({
                    "path": meta["path"],
                    "filename": meta["filename"],
                    "score": 1.0,
                    "modified_date": meta["modified_date"],
                    "extension": meta["extension"],
                    "match_type": "type",
                })
        return results[:top_k]

    # ── 3. Semantic similarity search ─────────────────────────────────────────
    query_embedding = generate_embedding(query)
    scores = cosine_similarity_batch(query_embedding, embeddings)

    # Rank all files by score descending
    ranked_indices = np.argsort(scores)[::-1]

    for idx in ranked_indices[:top_k]:
        meta = metadata[idx]
        score = float(scores[idx])

        # Only include results with meaningful similarity
        if score < 0.1:
            break

        results.append({
            "path": meta["path"],
            "filename": meta["filename"],
            "score": round(score, 4),
            "modified_date": meta["modified_date"],
            "extension": meta["extension"],
            "match_type": "semantic",
        })

    return results
