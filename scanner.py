"""
scanner.py — SecondBrain AI
Recursively scans folders and collects file metadata for indexing.
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path

# File types supported by SecondBrain AI
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".png", ".jpg", ".jpeg", ".py"}

# Cache file to avoid re-indexing unchanged files
CACHE_FILE = "secondbrain_cache.json"


def get_file_metadata(file_path: str) -> dict:
    """
    Returns metadata dictionary for a given file path.
    Includes size, modification time, and human-readable date.
    """
    stat = os.stat(file_path)
    mod_timestamp = stat.st_mtime
    mod_date = datetime.fromtimestamp(mod_timestamp)

    return {
        "path": str(file_path),
        "filename": os.path.basename(file_path),
        "extension": Path(file_path).suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_timestamp": mod_timestamp,
        "modified_date": mod_date.strftime("%Y-%m-%d"),
        "modified_day": mod_date.day,
        "modified_month": mod_date.month,
        "modified_year": mod_date.year,
    }


def scan_folder(folder_path: str) -> list[dict]:
    """
    Recursively scans a folder and returns a list of supported file metadata.
    Skips hidden files and system directories.
    """
    files = []
    folder_path = os.path.abspath(folder_path)

    if not os.path.exists(folder_path):
        print(f"[Scanner] Folder not found: {folder_path}")
        return files

    print(f"[Scanner] Scanning: {folder_path}")

    for root, dirs, filenames in os.walk(folder_path):
        # Skip hidden directories (e.g. .git, __pycache__)
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]

        for filename in filenames:
            ext = Path(filename).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                full_path = os.path.join(root, filename)
                try:
                    metadata = get_file_metadata(full_path)
                    files.append(metadata)
                except Exception as e:
                    print(f"[Scanner] Skipping {filename}: {e}")

    print(f"[Scanner] Found {len(files)} supported files.")
    return files


def load_cache() -> dict:
    """
    Loads the existing index cache from disk.
    Returns an empty dict if no cache exists.
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Scanner] Cache load failed: {e}")
    return {}


def save_cache(cache: dict):
    """
    Saves the updated cache to disk as JSON.
    """
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
        print(f"[Scanner] Cache saved ({len(cache)} entries).")
    except Exception as e:
        print(f"[Scanner] Cache save failed: {e}")


def get_new_or_modified_files(scanned_files: list[dict], cache: dict) -> list[dict]:
    """
    Compares scanned files against cache.
    Returns only files that are new or have been modified since last index.
    """
    to_process = []
    for file_info in scanned_files:
        path = file_info["path"]
        cached_ts = cache.get(path, {}).get("modified_timestamp", 0)
        if file_info["modified_timestamp"] > cached_ts:
            to_process.append(file_info)

    print(f"[Scanner] {len(to_process)} new/modified files to index.")
    return to_process
