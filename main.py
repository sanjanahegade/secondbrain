"""
main.py — SecondBrain AI
Tkinter GUI application.
Provides:
  - Folder selection and indexing
  - Search bar with real-time semantic search
  - Results list with relevance scores
  - Double-click to open files
  - Status bar with indexing progress
"""

import os
import sys
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Internal modules
from scanner import scan_folder, load_cache, save_cache, get_new_or_modified_files
from extractor import extract_content
from embeddings import (
    generate_embeddings_batch,
    load_index,
    save_index,
    add_to_index,
)
from ai_search import search

# ── App colours ───────────────────────────────────────────────────────────────

BG_DARK   = "#0f0f17"
BG_CARD   = "#1a1a26"
BG_INPUT  = "#22223a"
ACCENT    = "#7f77dd"
ACCENT2   = "#1d9e75"
TEXT_MAIN = "#e8e8f0"
TEXT_MUTED= "#6b6b80"
DANGER    = "#d85a30"


class SecondBrainApp:
    """Main application class for SecondBrain AI."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SecondBrain AI — Local Semantic Search")
        self.root.geometry("900x680")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(700, 500)

        # In-memory index state
        self.metadata: list[dict] = []
        self.embeddings = None
        self.indexed_folder: str = ""

        # Load existing index on startup
        self.metadata, self.embeddings = load_index()

        self._build_ui()
        self._set_status(
            f"Ready. {len(self.metadata)} files indexed. Select a folder to reindex."
            if self.metadata else
            "Welcome! Select a folder to start indexing."
        )

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        """Build all UI components."""
        self._build_header()
        self._build_folder_row()
        self._build_search_row()
        self._build_results_area()
        self._build_status_bar()

    def _build_header(self):
        header = tk.Frame(self.root, bg=BG_DARK, pady=16)
        header.pack(fill="x", padx=24)

        tk.Label(
            header,
            text="🧠 SecondBrain AI",
            font=("Courier New", 20, "bold"),
            fg=ACCENT,
            bg=BG_DARK,
        ).pack(side="left")

        tk.Label(
            header,
            text="Local · Offline · Semantic",
            font=("Courier New", 10),
            fg=TEXT_MUTED,
            bg=BG_DARK,
        ).pack(side="left", padx=12, pady=4)

    def _build_folder_row(self):
        row = tk.Frame(self.root, bg=BG_DARK)
        row.pack(fill="x", padx=24, pady=(0, 10))

        self.folder_var = tk.StringVar(value="No folder selected")
        tk.Label(
            row,
            textvariable=self.folder_var,
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_DARK,
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        tk.Button(
            row,
            text="📁  Choose Folder",
            command=self._choose_folder,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            activebackground=ACCENT,
            activeforeground="#fff",
            font=("Segoe UI", 9),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            row,
            text="⟳  Reindex",
            command=self._reindex,
            bg=BG_CARD,
            fg=ACCENT,
            activebackground=ACCENT,
            activeforeground="#fff",
            font=("Segoe UI", 9),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="right", padx=(8, 0))

    def _build_search_row(self):
        row = tk.Frame(self.root, bg=BG_DARK)
        row.pack(fill="x", padx=24, pady=(0, 14))

        self.search_var = tk.StringVar()
        self.search_entry = tk.Entry(
            row,
            textvariable=self.search_var,
            font=("Segoe UI", 13),
            bg=BG_INPUT,
            fg=TEXT_MAIN,
            insertbackground=ACCENT,
            relief="flat",
            bd=0,
        )
        self.search_entry.pack(side="left", fill="x", expand=True, ipady=10, ipadx=12)
        self.search_entry.bind("<Return>", lambda e: self._run_search())
        self.search_entry.insert(0, 'Try: "pdf about AI"  /  "image from yesterday"  /  "python notes"')
        self.search_entry.config(fg=TEXT_MUTED)
        self.search_entry.bind("<FocusIn>", self._clear_placeholder)
        self.search_entry.bind("<FocusOut>", self._restore_placeholder)

        tk.Button(
            row,
            text="Search",
            command=self._run_search,
            bg=ACCENT,
            fg="#fff",
            activebackground="#534AB7",
            activeforeground="#fff",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            padx=20,
            pady=10,
            cursor="hand2",
        ).pack(side="right", padx=(10, 0))

    def _build_results_area(self):
        container = tk.Frame(self.root, bg=BG_DARK)
        container.pack(fill="both", expand=True, padx=24, pady=(0, 8))

        # Column headers
        header_row = tk.Frame(container, bg=BG_CARD, pady=6)
        header_row.pack(fill="x")
        for text, width, anchor in [
            ("Filename", 320, "w"),
            ("Type", 60, "center"),
            ("Score", 80, "center"),
            ("Modified", 110, "center"),
            ("Path", 300, "w"),
        ]:
            tk.Label(
                header_row,
                text=text,
                width=width // 8,
                font=("Segoe UI", 9, "bold"),
                fg=TEXT_MUTED,
                bg=BG_CARD,
                anchor=anchor,
            ).pack(side="left", padx=6)

        # Scrollable results list using Treeview
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "SB.Treeview",
            background=BG_CARD,
            foreground=TEXT_MAIN,
            fieldbackground=BG_CARD,
            rowheight=34,
            font=("Segoe UI", 10),
            borderwidth=0,
        )
        style.configure(
            "SB.Treeview.Heading",
            background=BG_DARK,
            foreground=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "SB.Treeview",
            background=[("selected", ACCENT)],
            foreground=[("selected", "#fff")],
        )

        tree_frame = tk.Frame(container, bg=BG_CARD)
        tree_frame.pack(fill="both", expand=True, pady=(2, 0))

        self.tree = ttk.Treeview(
            tree_frame,
            columns=("filename", "ext", "score", "date", "path"),
            show="headings",
            style="SB.Treeview",
            selectmode="browse",
        )
        self.tree.heading("filename", text="Filename")
        self.tree.heading("ext",      text="Type")
        self.tree.heading("score",    text="Score")
        self.tree.heading("date",     text="Modified")
        self.tree.heading("path",     text="Full Path")

        self.tree.column("filename", width=300, anchor="w")
        self.tree.column("ext",      width=60,  anchor="center")
        self.tree.column("score",    width=80,  anchor="center")
        self.tree.column("date",     width=110, anchor="center")
        self.tree.column("path",     width=340, anchor="w")

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

        # Double-click to open
        self.tree.bind("<Double-1>", self._open_selected_file)

        # Instruction label below results
        tk.Label(
            container,
            text="↑ Double-click any result to open the file",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_DARK,
        ).pack(anchor="w", pady=(4, 0))

    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="Ready")
        bar = tk.Frame(self.root, bg=BG_CARD, pady=6)
        bar.pack(fill="x", side="bottom")

        self.progress = ttk.Progressbar(
            bar, mode="indeterminate", length=140
        )
        self.progress.pack(side="right", padx=12)

        tk.Label(
            bar,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            anchor="w",
        ).pack(side="left", padx=12)

    # ── Placeholder helpers ───────────────────────────────────────────────────

    def _clear_placeholder(self, event):
        if self.search_entry.cget("fg") == TEXT_MUTED:
            self.search_entry.delete(0, "end")
            self.search_entry.config(fg=TEXT_MAIN)

    def _restore_placeholder(self, event):
        if not self.search_var.get():
            self.search_entry.insert(0, 'Try: "pdf about AI"  /  "image from yesterday"  /  "python notes"')
            self.search_entry.config(fg=TEXT_MUTED)

    # ── Folder & Indexing ─────────────────────────────────────────────────────

    def _choose_folder(self):
        """Open folder dialog and trigger indexing."""
        folder = filedialog.askdirectory(title="Select folder to index")
        if folder:
            self.indexed_folder = folder
            self.folder_var.set(f"📂  {folder}")
            self._reindex()

    def _reindex(self):
        """Start indexing in a background thread to keep the GUI responsive."""
        if not self.indexed_folder:
            messagebox.showinfo("No Folder", "Please choose a folder first.")
            return
        thread = threading.Thread(target=self._index_worker, daemon=True)
        thread.start()

    def _index_worker(self):
        """
        Background worker: scans, extracts, embeds, and saves the index.
        Updates the status bar as it progresses.
        """
        try:
            self._set_status("Scanning folder...")
            self._start_progress()

            # 1. Scan
            all_files = scan_folder(self.indexed_folder)
            cache = load_cache()
            new_files = get_new_or_modified_files(all_files, cache)

            if not new_files:
                self._set_status(
                    f"Index up to date. {len(self.metadata)} files indexed."
                )
                self._stop_progress()
                return

            # 2. Extract text content
            self._set_status(f"Extracting content from {len(new_files)} files...")
            texts = []
            valid_files = []
            for i, file_info in enumerate(new_files):
                self._set_status(
                    f"Extracting ({i+1}/{len(new_files)}): {file_info['filename']}"
                )
                content = extract_content(file_info["path"], file_info["extension"])
                # Even files with no text get a filename-based fallback
                if not content.strip():
                    content = file_info["filename"]
                file_info["content"] = content
                texts.append(content)
                valid_files.append(file_info)

            # 3. Generate embeddings
            self._set_status(f"Generating embeddings for {len(valid_files)} files...")
            new_embeddings = generate_embeddings_batch(texts)

            # 4. Merge into existing index
            self.metadata, self.embeddings = add_to_index(
                self.metadata, self.embeddings, valid_files, new_embeddings
            )

            # 5. Save
            save_index(self.metadata, self.embeddings)

            # 6. Update cache timestamps
            for file_info in valid_files:
                cache[file_info["path"]] = {
                    "modified_timestamp": file_info["modified_timestamp"]
                }
            save_cache(cache)

            self._set_status(
                f"✓ Indexed {len(self.metadata)} files total. Ready to search."
            )

        except Exception as e:
            self._set_status(f"Indexing error: {e}")
            print(f"[Main] Indexing error: {e}")
        finally:
            self._stop_progress()

    # ── Search ────────────────────────────────────────────────────────────────

    def _run_search(self):
        """Execute search and display results in the tree."""
        query = self.search_var.get().strip()

        # Ignore placeholder text
        if not query or self.search_entry.cget("fg") == TEXT_MUTED:
            return

        if not self.metadata or self.embeddings is None:
            messagebox.showinfo(
                "Not Indexed",
                "No files indexed yet. Please choose a folder and wait for indexing to complete.",
            )
            return

        self._set_status(f'Searching: "{query}" ...')
        results = search(query, self.metadata, self.embeddings, top_k=30)

        # Clear old results
        for row in self.tree.get_children():
            self.tree.delete(row)

        if not results:
            self._set_status(f'No results found for "{query}".')
            return

        # Populate results
        for r in results:
            ext = r["extension"].lstrip(".")
            score_display = (
                f"{r['score']:.0%}" if r["match_type"] == "semantic"
                else r["match_type"].upper()
            )
            # Colour rows by file type
            tag = ext if ext in ("pdf", "py", "png", "jpg", "jpeg", "txt") else "other"
            self.tree.insert(
                "",
                "end",
                values=(
                    r["filename"],
                    ext.upper(),
                    score_display,
                    r["modified_date"],
                    r["path"],
                ),
                tags=(tag,),
            )

        # Tag colours per type
        self.tree.tag_configure("pdf",  foreground="#d85a30")
        self.tree.tag_configure("py",   foreground="#fac775")
        self.tree.tag_configure("txt",  foreground="#afa9ec")
        self.tree.tag_configure("png",  foreground="#1d9e75")
        self.tree.tag_configure("jpg",  foreground="#1d9e75")
        self.tree.tag_configure("jpeg", foreground="#1d9e75")

        self._set_status(f'Found {len(results)} results for "{query}".')

    # ── File opening ──────────────────────────────────────────────────────────

    def _open_selected_file(self, event):
        """Open the double-clicked file using the OS default application."""
        selected = self.tree.selection()
        if not selected:
            return
        values = self.tree.item(selected[0], "values")
        if not values:
            return
        file_path = values[4]  # "path" column
        if not os.path.exists(file_path):
            messagebox.showerror("File Not Found", f"Cannot find:\n{file_path}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(file_path)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", file_path])
            else:
                subprocess.Popen(["xdg-open", file_path])
        except Exception as e:
            messagebox.showerror("Open Error", f"Could not open file:\n{e}")

    # ── Status bar helpers ────────────────────────────────────────────────────

    def _set_status(self, message: str):
        """Thread-safe status bar update."""
        self.root.after(0, lambda: self.status_var.set(message))

    def _start_progress(self):
        self.root.after(0, self.progress.start)

    def _stop_progress(self):
        self.root.after(0, self.progress.stop)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()

    # App icon (optional — comment out if icon file missing)
    try:
        root.iconbitmap("icon.ico")
    except Exception:
        pass

    app = SecondBrainApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
