"""
extractor.py — SecondBrain AI (Fast Version)
Extracts text content from all supported file types.
BLIP image captioning is DISABLED by default (too slow on CPU).
Images are understood via OCR + filename only.
Set USE_BLIP = True below only if you have a GPU.
"""
 
import os
 
# ── Toggle BLIP on/off ────────────────────────────────────────────────────────
# BLIP is accurate but takes 1-3 minutes per image on CPU.
# Set to True only if you have a dedicated GPU (NVIDIA).
USE_BLIP = False
 
 
# ── Text files ────────────────────────────────────────────────────────────────
 
def extract_txt(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        print(f"[Extractor] TXT error {file_path}: {e}")
        return ""
 
 
# ── PDF files ─────────────────────────────────────────────────────────────────
 
def extract_pdf(file_path: str) -> str:
    try:
        import PyPDF2
        text_parts = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text.strip())
        return "\n".join(text_parts)
    except Exception as e:
        print(f"[Extractor] PDF error {file_path}: {e}")
        return ""
 
 
# ── Image files ───────────────────────────────────────────────────────────────
 
def extract_ocr(file_path: str) -> str:
    try:
        import pytesseract
        from PIL import Image
        # Uncomment if tesseract not in PATH on Windows:
        # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        img = Image.open(file_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except ImportError:
        return ""
    except Exception as e:
        print(f"[Extractor] OCR error {file_path}: {e}")
        return ""
 
 
def extract_image_caption_blip(file_path: str) -> str:
    try:
        from PIL import Image
        from transformers import BlipProcessor, BlipForConditionalGeneration
        import torch
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        model.eval()
        img = Image.open(file_path).convert("RGB")
        inputs = processor(img, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50)
        return processor.decode(output[0], skip_special_tokens=True).strip()
    except Exception as e:
        print(f"[Extractor] BLIP error {file_path}: {e}")
        return ""
 
 
def extract_image(file_path: str) -> str:
    parts = []
    # Filename as search hint
    filename = os.path.splitext(os.path.basename(file_path))[0]
    filename_text = filename.replace("_", " ").replace("-", " ")
    if filename_text:
        parts.append(f"Filename: {filename_text}")
    # OCR (fast)
    ocr_text = extract_ocr(file_path)
    if ocr_text:
        parts.append(f"Text in image: {ocr_text}")
    # BLIP only if enabled
    if USE_BLIP:
        caption = extract_image_caption_blip(file_path)
        if caption:
            parts.append(f"Image description: {caption}")
    return "\n".join(parts)
 
 
# ── Unified entry point ───────────────────────────────────────────────────────
 
def extract_content(file_path: str, extension: str) -> str:
    ext = extension.lower()
    if ext in (".txt", ".py"):
        return extract_txt(file_path)
    elif ext == ".pdf":
        return extract_pdf(file_path)
    elif ext in (".png", ".jpg", ".jpeg"):
        return extract_image(file_path)
    else:
        return ""
 