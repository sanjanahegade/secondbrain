# 🧠 SecondBrain AI

**Local · Offline · Multimodal Semantic File Search**

SecondBrain AI understands what's *inside* your files — not just their names. Search across PDFs, images, text files, and Python scripts using natural language.

---

## Features

| Feature | Description |
|---|---|
| 🔍 Semantic search | Finds files by meaning, not keywords |
| 🖼️ Image understanding | OCR text extraction + optional BLIP captioning|
| 📄 PDF extraction | Full text indexing via PyPDF2 |
| 📅 Date queries | `today`, `yesterday`, `14`, `05-05-2026` |
| ⚡ Type shortcuts | `pdf`, `pho`, `txt`, `py` |
| 🔒 Fully offline | No cloud, no API keys, runs locally |

---

## Supported File Types

`.txt` · `.pdf` · `.py` · `.png` · `.jpg` · `.jpeg`

---

## Quick Start (Windows)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

> For CPU-only (no GPU), replace torch with the CPU build:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 2. Install Tesseract OCR (for image text extraction)

Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

Default install path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

If installed elsewhere, update `extractor.py` line:
```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Your\Path\tesseract.exe"
```

### 3. Run the app

```bash
python main.py
```

---

## How to Use

1. Click **Choose Folder** and select any folder on your computer
2. Wait for indexing to complete (first run downloads AI models ~500 MB)
3. Type any query in the search bar and press **Enter** or click **Search**
4. **Double-click** any result to open the file

---

## Example Queries

```
image containing DBMS notes
pdf about machine learning
python notes from yesterday
beach sunset image
binary tree explanation
files from 05-05-2026
pdf
pho
py
```

---

## Project Structure

```
SecondBrainAI/
├── main.py          # Tkinter GUI
├── scanner.py       # Folder scanner + cache
├── extractor.py     # Text / OCR / BLIP extraction
├── embeddings.py    # Sentence Transformer embeddings
├── ai_search.py     # Semantic search engine
├── requirements.txt
└── README.md
```

Generated files (created on first run):
```
secondbrain_cache.json       # File modification timestamps
secondbrain_metadata.json    # Indexed file metadata
secondbrain_embeddings.npy   # Stored embedding vectors
```

---

## How It Works

```
Folder Scanner
    ↓
File Extractor  (txt/py → read · pdf → PyPDF2 · images → OCR + BLIP)
    ↓
Embedding Generator  (Sentence Transformers: all-MiniLM-L6-v2)
    ↓
Vector Index  (NumPy array, persisted to disk)
    ↓
Semantic Search  (cosine similarity ranking)
    ↓
Tkinter GUI  (results with scores, double-click to open)
```

---

## Performance Notes

- **First run**: downloads ~500 MB of AI models (BLIP + Sentence Transformers)
- **Subsequent runs**: models load from local cache in seconds
- **Re-indexing**: only processes new or modified files (incremental)
- **Large folders**: indexing runs in a background thread — GUI stays responsive

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `tesseract not found` | Install Tesseract OCR and update path in `extractor.py` |
| `CUDA out of memory` | Use CPU-only torch build |
| `No module named 'transformers'` | Run `pip install transformers` |
| Images not captioned | BLIP requires ~1.5 GB RAM — close other apps |
| Slow first search | Model is loading; subsequent searches are fast |

---

## Tech Stack

- **Python 3.11+**
- **Tkinter** — GUI
- **Sentence Transformers** — semantic embeddings
- **PyPDF2** — PDF text extraction
- **pytesseract** — OCR
- **BLIP (HuggingFace)** — image captioning
- **NumPy** — vector math and cosine similarity

---

*Built with ❤️ as a local-first AI tool. No data leaves your machine.*
