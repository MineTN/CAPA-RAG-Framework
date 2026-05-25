"""
MNCapa Query - Query and Analysis Module (Module 3)

Connects to ChromaDB, performs hybrid retrieval (dense + BM25) with
MMR-based reranking, and generates structured analysis of quality records
(CAPA, NCR, 8D, deviation reports, and similar) using a locally hosted
LLM through LM Studio or any OpenAI-compatible API.

Part of the CAPA RAG Framework v1.0
Repository: https://github.com/MineTN/capa-rag-framework
"""
import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox, ttk
import time
import threading
import traceback
import requests
import numpy as np
import chromadb
from pathlib import Path
import json
from typing import List, Dict, Any, Set
import re
from datetime import datetime

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, load_index_from_storage, VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever

try:
    from llama_index.retrievers.bm25 import BM25Retriever
    BM25_AVAILABLE = True
except Exception:
    BM25_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-large"

# ── Colour palette ────────────────────────────────────────────────────────────
BG_MAIN    = "#2E3440"
BG_FRAME   = "#3B4252"
BG_ENTRY   = "#434C5E"
FG_TEXT    = "#ECEFF4"
FG_GRAY    = "#D8DEE9"
COL_BLUE   = "#5E81AC"
COL_GREEN  = "#A3BE8C"
COL_RED    = "#BF616A"
COL_ORANGE = "#D08770"
COL_CYAN   = "#88C0D0"
COL_PURPLE = "#B48EAD"


# ---------------------------
# Helpers
# ---------------------------
def safe_get_text_from_node(n):
    try:
        return n.node.get_content()
    except Exception:
        try:
            return n.get_content()
        except Exception:
            try:
                return n.text
            except Exception:
                return str(n)


def cos_sim(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def mmr_select(query_emb, cand_embs, k=10, lambda_val=0.6):
    """MMR selection using vectorized numpy operations (O(n) per iteration)."""
    if not cand_embs:
        return []

    q = np.array(query_emb, dtype=float)
    cand_matrix = np.array(cand_embs, dtype=float)

    q_norm_val = np.linalg.norm(q)
    q_normed = q / q_norm_val if q_norm_val > 0 else q

    norms = np.linalg.norm(cand_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    cand_normed = cand_matrix / norms

    sim_q = cand_normed @ q_normed           # (n,)
    pair_sim = cand_normed @ cand_normed.T   # (n, n) — single matrix op

    n = len(cand_embs)
    if np.all(sim_q == 0):
        return list(range(min(k, n)))

    selected = []
    remaining = list(range(n))

    first_idx = int(np.nanargmax(sim_q))
    selected.append(first_idx)
    remaining.remove(first_idx)

    while len(selected) < min(k, n) and remaining:
        rem = np.array(remaining)
        relevance = sim_q[rem]
        diversity = pair_sim[rem][:, selected].max(axis=1)
        scores = lambda_val * relevance - (1 - lambda_val) * diversity
        best_idx = remaining[int(np.argmax(scores))]
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


def query_lmstudio_chat(server_base, model, prompt, timeout=300):
    """
    Try chat endpoint first; if that returns 400, try completions.
    Does NOT auto-switch models — caller is responsible for model selection.
    """
    base = server_base.rstrip("/")

    chat_url = base + "/v1/chat/completions"
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 1500,
        "stream": False,
    }
    try:
        resp = requests.post(chat_url, json=chat_payload, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            try:
                return data["choices"][0]["message"]["content"]
            except Exception:
                return str(data)
        if resp.status_code != 400:
            resp.raise_for_status()
    except requests.RequestException:
        pass

    comp_url = base + "/v1/completions"
    comp_payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.1,
        "max_tokens": 1500,
        "stream": False,
    }
    resp = requests.post(comp_url, json=comp_payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    try:
        return data["choices"][0]["text"]
    except Exception:
        return str(data)


# ---------------------------
# GUI
# ---------------------------
class RAGApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNCapa Query - Analysis System")
        self.root.configure(bg=BG_MAIN)
        self.root.geometry("1200x1000")

        # Settings
        self.db_path            = tk.StringVar(value="./chroma_db")
        self.embed_path         = tk.StringVar(value="./models")
        self.server_url         = tk.StringVar(value="http://127.0.0.1:1234")
        self.model_name         = tk.StringVar(value="google/gemma-3n-e4b")
        self.max_contexts       = tk.IntVar(value=10)
        self.similarity_top_k   = tk.IntVar(value=50)
        self.relevance_lambda   = tk.DoubleVar(value=0.6)
        self.retrieval_mode     = tk.StringVar(value="hybrid")
        self.bm25_weight        = tk.DoubleVar(value=0.3)

        # CAPA config
        self.capa_config: Dict[str, Any] = {}
        self.capa_config_path = tk.StringVar(value="capa_config.json")

        # DB / collection selectors
        self.db_selector        = None
        self.collection_selector = None
        self.available_dbs      = []
        self.current_db_path    = tk.StringVar(value="./chroma_db")

        # CAPA filters
        self.status_filter          = tk.StringVar(value="")
        self.department_filter      = tk.StringVar(value="")
        self.risk_filter            = tk.IntVar(value=0)
        self.problem_category_filter = tk.StringVar(value="")
        self.repeated_filter        = tk.StringVar(value="")
        self.age_filter             = tk.IntVar(value=0)

        # Internal state
        self.sel_texts          = []
        self.current_query      = ""
        self.current_query_emb  = None
        self._embed_model       = None
        self._cancel_requested  = False
        self._query_thread      = None
        self._analysis_results: List[Dict] = []   # for export

        self.create_widgets()
        self.load_capa_config()

    # ──────────────────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────────────────

    def create_widgets(self):
        # Scrollable outer container
        outer = tk.Frame(self.root, bg=BG_MAIN)
        outer.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(outer, bg=BG_MAIN, highlightthickness=0)
        self._vscroll = tk.Scrollbar(outer, orient=tk.VERTICAL, command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._vscroll.set)
        self._vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        main_frame = tk.Frame(self._canvas, bg=BG_MAIN, padx=20, pady=20)
        self._canvas_window = self._canvas.create_window((0, 0), window=main_frame, anchor="nw")

        main_frame.bind("<Configure>", lambda e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>", lambda e: self._canvas.itemconfig(self._canvas_window, width=e.width))

        def _mw(event): self._canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        def _mw_linux(event): self._canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
        self._canvas.bind_all("<MouseWheel>", _mw)
        self._canvas.bind_all("<Button-4>",   _mw_linux)
        self._canvas.bind_all("<Button-5>",   _mw_linux)

        # ── Settings Frame ────────────────────────────────────────────────────
        settings_frame = tk.LabelFrame(
            main_frame, text="⚙️ System Settings", font=("Arial", 12, "bold"),
            bg=BG_FRAME, fg=FG_TEXT, padx=15, pady=15,
        )
        settings_frame.pack(fill=tk.X, pady=(0, 15))
        settings_frame.columnconfigure(1, weight=1)

        self.create_path_selector(settings_frame, "🗄️ ChromaDB Path:", self.db_path, self.browse_db, 0)

        tk.Label(settings_frame, text="📁 Select DB:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=0, column=2, sticky="w", padx=10)
        self.db_selector = ttk.Combobox(settings_frame, textvariable=self.current_db_path, state="readonly", width=50)
        self.db_selector.grid(row=0, column=3, sticky="ew", padx=5)
        tk.Button(settings_frame, text="🔄 Refresh", command=self.refresh_db_list, bg=COL_BLUE, fg=FG_TEXT, font=("Arial", 10), relief=tk.FLAT, cursor="hand2").grid(row=0, column=4)

        self.create_path_selector(settings_frame, "🔎 Embedding Model:", self.embed_path, self.browse_embed_model, 1)

        tk.Label(settings_frame, text="📊 Collection:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=1, column=2, sticky="w", padx=10)
        self.collection_selector = ttk.Combobox(settings_frame, state="readonly", width=50)
        self.collection_selector.grid(row=1, column=3, sticky="ew", padx=5)
        self.collection_selector.bind("<<ComboboxSelected>>", self.refresh_collections)
        tk.Button(settings_frame, text="🔄 Refresh", command=lambda: self.refresh_collections(), bg=COL_BLUE, fg=FG_TEXT, font=("Arial", 10), relief=tk.FLAT, cursor="hand2").grid(row=1, column=4)

        tk.Label(settings_frame, text="🌐 LM Studio URL:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=2, column=0, sticky="w", pady=8, padx=(0, 10))
        tk.Entry(settings_frame, textvariable=self.server_url, width=60, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10)).grid(row=2, column=1, sticky="ew", padx=(0, 10))

        tk.Label(settings_frame, text="🤖 LLM Model:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=3, column=0, sticky="w", pady=8, padx=(0, 10))
        self.model_entry = tk.Entry(settings_frame, textvariable=self.model_name, width=60, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10))
        self.model_entry.grid(row=3, column=1, sticky="ew", padx=(0, 10))
        tk.Button(settings_frame, text="🔄 Update Models", command=self.update_models, bg=COL_BLUE, fg=FG_TEXT, font=("Arial", 10), relief=tk.FLAT, cursor="hand2").grid(row=3, column=2, padx=(5, 0))

        context_frame = tk.Frame(settings_frame, bg=BG_FRAME)
        context_frame.grid(row=4, column=0, columnspan=2, sticky="w", pady=8)
        tk.Label(context_frame, text="📊 Max Context:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).pack(side=tk.LEFT)
        tk.Entry(context_frame, textvariable=self.max_contexts, width=8, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10)).pack(side=tk.LEFT, padx=(5, 20))
        tk.Label(context_frame, text="⚖️ Relevance (λ):", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).pack(side=tk.LEFT)
        tk.Entry(context_frame, textvariable=self.relevance_lambda, width=8, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10)).pack(side=tk.LEFT, padx=(5, 0))

        tk.Label(settings_frame, text="🔍 Candidate Pool (Top-K):", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=5, column=0, sticky="w", pady=8, padx=(0, 10))
        tk.Entry(settings_frame, textvariable=self.similarity_top_k, width=8, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10)).grid(row=5, column=1, sticky="w")

        # ── Retrieval mode + Filters ──────────────────────────────────────────
        combined_frame = tk.Frame(settings_frame, bg=BG_FRAME)
        combined_frame.grid(row=6, column=0, columnspan=5, sticky="ew", pady=10)
        combined_frame.columnconfigure(0, weight=1)
        combined_frame.columnconfigure(1, weight=1)

        mode_frame = tk.LabelFrame(combined_frame, text="🔬 Retrieval Mode", font=("Arial", 10, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=8, pady=6)
        mode_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        mode_row = tk.Frame(mode_frame, bg=BG_FRAME)
        mode_row.pack(fill=tk.X)
        for lbl, val in [("⚡Dense", "dense"), ("🔤BM25", "bm25"), ("🎯Hybrid", "hybrid")]:
            tk.Radiobutton(mode_row, text=lbl, variable=self.retrieval_mode, value=val, bg=BG_FRAME, fg=FG_TEXT, selectcolor=COL_BLUE, font=("Arial", 9)).pack(side=tk.LEFT, padx=(0, 6))
        tk.Label(mode_row, text="BM25:", bg=BG_FRAME, fg=COL_CYAN, font=("Arial", 9)).pack(side=tk.LEFT)
        tk.Scale(mode_row, from_=0.1, to=0.9, orient=tk.HORIZONTAL, variable=self.bm25_weight, resolution=0.1, length=120, bg=BG_FRAME, fg=FG_TEXT, troughcolor=BG_ENTRY, activebackground=COL_BLUE, sliderlength=15).pack(side=tk.LEFT, padx=(2, 0))

        filters_frame = tk.LabelFrame(combined_frame, text="🔍 CAPA Filters", font=("Arial", 10, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=10, pady=8)
        filters_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        fg = tk.Frame(filters_frame, bg=BG_FRAME)
        fg.pack(fill=tk.X)
        tk.Label(fg, text="Status:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=0, column=0, sticky="w", padx=3)
        ttk.Combobox(fg, textvariable=self.status_filter, values=["", "Open", "Closed", "In Progress"], width=10, state="readonly").grid(row=0, column=1, padx=3)
        tk.Label(fg, text="Dept:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=0, column=2, sticky="w", padx=3)
        ttk.Entry(fg, textvariable=self.department_filter, width=12).grid(row=0, column=3, padx=3)
        tk.Label(fg, text="Min Risk:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=0, column=4, sticky="w", padx=3)
        ttk.Entry(fg, textvariable=self.risk_filter, width=8).grid(row=0, column=5, padx=3)
        tk.Label(fg, text="Prob.Cat:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=1, column=0, sticky="w", padx=3, pady=(5, 0))
        ttk.Combobox(fg, textvariable=self.problem_category_filter, values=["", "Quality", "Safety", "Process", "Equipment", "Personnel"], width=10, state="readonly").grid(row=1, column=1, padx=3, pady=(5, 0))
        tk.Label(fg, text="Repeated:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=1, column=2, sticky="w", padx=3, pady=(5, 0))
        ttk.Combobox(fg, textvariable=self.repeated_filter, values=["", "Yes", "No"], width=6, state="readonly").grid(row=1, column=3, padx=3, pady=(5, 0))
        tk.Label(fg, text="Max Age:", bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 9)).grid(row=1, column=4, sticky="w", padx=3, pady=(5, 0))
        ttk.Entry(fg, textvariable=self.age_filter, width=8).grid(row=1, column=5, padx=3, pady=(5, 0))
        btn_row = tk.Frame(filters_frame, bg=BG_FRAME)
        btn_row.pack(fill=tk.X, pady=(8, 0))
        tk.Button(btn_row, text="🗑️ Clear Filters", command=self.clear_filters, bg=COL_RED, fg=FG_TEXT, font=("Arial", 10, "bold"), padx=12, pady=4, relief=tk.FLAT, cursor="hand2").pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="⚙️ Load Config", command=self.load_capa_config, bg=COL_BLUE, fg=FG_TEXT, font=("Arial", 10, "bold"), padx=12, pady=4, relief=tk.FLAT, cursor="hand2").pack(side=tk.LEFT)

        # ── Query Frame ───────────────────────────────────────────────────────
        query_frame = tk.LabelFrame(main_frame, text="❓ Query Input", font=("Arial", 12, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=15, pady=8)
        query_frame.pack(fill=tk.X, pady=(0, 15))

        self.query_box = scrolledtext.ScrolledText(query_frame, height=3, width=80, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Arial", 11), wrap=tk.WORD)
        self.query_box.pack(fill=tk.X, pady=(5, 10))

        button_frame = tk.Frame(query_frame, bg=BG_FRAME)
        button_frame.pack(fill=tk.X)

        self.start_button = self._make_btn(button_frame, "🚀 Start Search", self.run_query, COL_BLUE)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))

        self.cancel_button = self._make_btn(button_frame, "⏹ Cancel", self.cancel_query, COL_RED)
        self.cancel_button.pack(side=tk.LEFT, padx=(0, 5))
        self.cancel_button.config(state=tk.DISABLED)

        self.cross_pattern_button = self._make_btn(button_frame, "🔗 Cross-Pattern", self.run_cross_pattern, COL_PURPLE)
        self.cross_pattern_button.pack(side=tk.LEFT, padx=(0, 5))
        self.cross_pattern_button.config(state=tk.DISABLED)

        self.export_button = self._make_btn(button_frame, "📥 Export to Excel", self.export_results, COL_ORANGE)
        self.export_button.pack(side=tk.LEFT, padx=(0, 5))
        self.export_button.config(state=tk.DISABLED)

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(button_frame, variable=self.progress_var, mode="determinate", length=150, maximum=100)
        self.progress_bar.pack(side=tk.RIGHT, padx=(10, 0))

        self.progress_label = tk.Label(button_frame, text="", bg=BG_FRAME, fg=COL_CYAN, font=("Arial", 9))
        self.progress_label.pack(side=tk.RIGHT, padx=(5, 0))

        # ── Metadata Frame ────────────────────────────────────────────────────
        metadata_frame = tk.LabelFrame(main_frame, text="📋 CAPA Metadata", font=("Arial", 12, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=15, pady=8)
        metadata_frame.pack(fill=tk.X, pady=(0, 15))
        self.metadata_box = scrolledtext.ScrolledText(metadata_frame, height=4, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 9), wrap=tk.WORD)
        self.metadata_box.pack(fill=tk.X, pady=(5, 0))

        # ── Results Frame ─────────────────────────────────────────────────────
        results_frame = tk.LabelFrame(main_frame, text="📋 Query Results", font=("Arial", 12, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=15, pady=8)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        self.response_box = scrolledtext.ScrolledText(results_frame, height=25, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Arial", 10), wrap=tk.WORD)
        self.response_box.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        # ── Debug Frame ───────────────────────────────────────────────────────
        debug_frame = tk.LabelFrame(main_frame, text="🔧 Process Logs", font=("Arial", 12, "bold"), bg=BG_FRAME, fg=FG_TEXT, padx=15, pady=8)
        debug_frame.pack(fill=tk.X)
        self.debug_box = scrolledtext.ScrolledText(debug_frame, height=5, bg=BG_ENTRY, fg=FG_GRAY, insertbackground=FG_TEXT, font=("Consolas", 9), wrap=tk.WORD)
        self.debug_box.pack(fill=tk.X, pady=(5, 0))

        self.refresh_db_list()
        self.refresh_collections()

    def _make_btn(self, parent, text, command, color):
        darken = {"#5E81AC": "#4C6A94", "#A3BE8C": "#8BA574", "#D08770": "#B86F58",
                  "#BF616A": "#A74D56", "#B48EAD": "#9C7A95"}
        return tk.Button(parent, text=text, command=command, bg=color, fg=FG_TEXT,
                         font=("Arial", 10, "bold"), padx=14, pady=4, relief=tk.FLAT, cursor="hand2",
                         activebackground=darken.get(color, color), activeforeground=FG_TEXT)

    def create_path_selector(self, parent, label_text, var, command, row):
        tk.Label(parent, text=label_text, bg=BG_FRAME, fg=FG_TEXT, font=("Arial", 10)).grid(row=row, column=0, sticky="w", pady=8, padx=(0, 10))
        tk.Entry(parent, textvariable=var, width=60, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 10)).grid(row=row, column=1, sticky="ew", padx=(0, 10))
        tk.Button(parent, text="📁", command=command, bg=COL_BLUE, fg=FG_TEXT, width=4, height=1, font=("Arial", 10), relief=tk.FLAT, cursor="hand2").grid(row=row, column=2)

    # ──────────────────────────────────────────────────────────────────────────
    # Browse helpers
    # ──────────────────────────────────────────────────────────────────────────

    def browse_db(self):
        p = filedialog.askdirectory(title="Select ChromaDB folder", initialdir="./chroma_db")
        if p:
            self.db_path.set(p)
            self._embed_model = None
            self.log(f"📁 ChromaDB path updated: {p}")
            self.refresh_db_list()

    def browse_embed_model(self):
        p = filedialog.askdirectory(title="Select Embedding Model folder", initialdir="./models")
        if p:
            self.embed_path.set(p)
            self._embed_model = None
            self.log(f"🔎 Embedding model path updated: {p}")

    def update_models(self):
        """Fetch available models from LM Studio and ask before switching."""
        try:
            base = self.server_url.get().rstrip("/")
            resp = requests.get(base + "/v1/models", timeout=10)
            if resp.status_code == 200:
                available = [m.get("id", "") for m in resp.json().get("data", [])]
                self.log(f"Available models: {available}")
                if available:
                    current = self.model_name.get()
                    if current not in available:
                        answer = messagebox.askyesno(
                            "Model Not Found",
                            f"'{current}' is not available.\nUse the first available model instead?\n→ '{available[0]}'",
                        )
                        if answer:
                            self.model_name.set(available[0])
                            self.log(f"Model updated: {available[0]}")
                    else:
                        self.log(f"Model already active: {current}")
                else:
                    self.log("⚠️ No models found")
            else:
                self.log(f"Could not fetch model list: {resp.status_code}")
        except Exception as e:
            self.log(f"Model update error: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # Thread-safe UI helpers
    # ──────────────────────────────────────────────────────────────────────────

    def log(self, *parts):
        txt = " ".join(str(p) for p in parts)
        print(txt)
        ts = time.strftime("%H:%M:%S")
        self.root.after(0, self._append_debug, f"[{ts}] {txt}")

    def _append_debug(self, text):
        self.debug_box.insert(tk.END, text + "\n")
        self.debug_box.see(tk.END)

    def _append_response(self, text):
        self.response_box.insert(tk.END, text)
        self.response_box.see(tk.END)

    def _update_metadata(self, text):
        self.metadata_box.delete("1.0", tk.END)
        self.metadata_box.insert(tk.END, text)

    def _set_progress(self, value, label=""):
        self.progress_var.set(value)
        self.progress_label.config(text=label)

    def _reset_ui(self):
        self.start_button.config(state=tk.NORMAL, text="🚀 Aramayı Başlat")
        self.cancel_button.config(state=tk.DISABLED)
        self._cancel_requested = False
        self.progress_var.set(0)
        self.progress_label.config(text="")
        # Enable action buttons based on available data
        cp_state = tk.NORMAL if len(self.sel_texts) >= 2 else tk.DISABLED
        self.cross_pattern_button.config(state=cp_state)
        ex_state = tk.NORMAL if self._analysis_results else tk.DISABLED
        self.export_button.config(state=ex_state)

    # ──────────────────────────────────────────────────────────────────────────
    # Config & DB management
    # ──────────────────────────────────────────────────────────────────────────

    def load_capa_config(self):
        try:
            config_path = self.capa_config_path.get()
            if not Path(config_path).exists():
                self.log(f"⚠️ Config file not found: {config_path}")
                return
            with open(config_path, "r", encoding="utf-8") as f:
                self.capa_config = json.load(f)
            self.log(f"✅ CAPA config loaded: {config_path}")
            self.log(f"   Vector targets: {self.capa_config.get('vector_targets', [])}")
            self.update_filter_options()
        except Exception as e:
            self.log(f"❌ Config load error: {e}")

    def update_filter_options(self):
        pass  # placeholder for dynamic filter population

    def refresh_db_list(self):
        chroma_base = Path(self.db_path.get())
        if not chroma_base.exists():
            self.log("❌ ChromaDB base path bulunamadı")
            return
        self.available_dbs = [str(p) for p in chroma_base.glob("*") if p.is_dir()]
        db_names = [Path(p).name for p in self.available_dbs]
        self.db_selector["values"] = db_names
        if self.available_dbs:
            self.current_db_path.set(self.available_dbs[0])
            self.log(f"📁 {len(self.available_dbs)} DB bulundu")
            self.refresh_collections()
        else:
            self.log("⚠️ Hiç DB bulunamadı")

    def refresh_collections(self, event=None):
        db_path = self.current_db_path.get()
        if not db_path:
            return
        try:
            client = chromadb.PersistentClient(path=db_path)
            collections = client.list_collections()
            coll_names = [c.name for c in collections]
            self.collection_selector["values"] = coll_names
            if coll_names:
                self.collection_selector.set(coll_names[0])
                self.log(f"📊 {len(coll_names)} collection: {db_path}")
            else:
                self.log(f"⚠️ {db_path} DB'sinde collection bulunamadı")
        except Exception as e:
            self.log(f"❌ Collection listeleme hatası: {e}")

    def clear_filters(self):
        self.status_filter.set("")
        self.department_filter.set("")
        self.risk_filter.set(0)
        self.problem_category_filter.set("")
        self.repeated_filter.set("")
        self.age_filter.set(0)
        self.log("🗑️ Tüm filtreler temizlendi")

    # ──────────────────────────────────────────────────────────────────────────
    # Embedding model
    # ──────────────────────────────────────────────────────────────────────────

    def ensure_embed_model(self):
        if self._embed_model is None:
            self.log("🔎 Loading embedding model...")
            self._embed_model = HuggingFaceEmbedding(model_name=self.embed_path.get())
            self.log("✅ Embedding model loaded")
        return self._embed_model

    # ──────────────────────────────────────────────────────────────────────────
    # Metadata & context helpers
    # ──────────────────────────────────────────────────────────────────────────

    def extract_metadata(self, node) -> Dict:
        try:
            if hasattr(node, "node") and hasattr(node.node, "metadata"):
                return node.node.metadata
            if hasattr(node, "metadata"):
                return node.metadata
        except Exception:
            pass
        return {}

    def estimate_tokens(self, text: str) -> int:
        return len(text) // 4

    def pack_contexts_dynamically(self, contexts: List[Dict], max_tokens: int = 3000) -> List[Dict]:
        packed = []
        current_tokens = 0
        for ctx in contexts:
            ctx_tokens = self.estimate_tokens(ctx["text"])
            if current_tokens + ctx_tokens < max_tokens:
                packed.append(ctx)
                current_tokens += ctx_tokens
            else:
                self.log(f"⚠️ Token limit: {len(packed)} contexts will be used")
                break
        return packed

    def create_context_summary(self, context: str, meta: Dict) -> str:
        problem = meta.get("problem_description", "") or re.search(r"Problem[:;]?\s*(.+?)(?:\n|$)", context[:200], re.IGNORECASE)
        root_cause = meta.get("root_cause", "")
        action = meta.get("corrective_action", "")
        p = problem if isinstance(problem, str) else (problem.group(1) if problem else "N/A")
        return f"Problem: {p[:100]} | Root Cause: {root_cause[:100]} | Action: {action[:100]}"

    def create_smart_summary(self, text: str, field_name: str) -> str:
        if not text or not isinstance(text, str):
            return str(text) if text else ""
        stopwords = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "with", "for", "as", "by"}
        words = text.lower().split()
        important = [w for w in words if w not in stopwords and len(w) > 3]
        if field_name == "root_cause":
            causes = [w for w in important if any(x in w for x in ["fail", "error", "wrong", "lack", "miss", "defect"])]
            return "Root cause: " + " ".join((causes or important)[:3])
        if field_name == "corrective_action":
            actions = [w for w in words if w in ["implement", "update", "train", "revise", "add", "remove", "fix", "correct", "improve"]]
            return "Actions: " + " ".join((actions or important)[:3])
        sentences = text.split(".")
        return sentences[0] if sentences else " ".join(important[:10])

    # ──────────────────────────────────────────────────────────────────────────
    # Query parsing & field-priority retrieval
    # ──────────────────────────────────────────────────────────────────────────

    def parse_query_target(self, query: str) -> Dict[str, Any]:
        query_lower = query.lower()
        vector_targets = self.capa_config.get("vector_targets", [])
        field_patterns = {
            "problem": "problem_description", "root_cause": "root_cause",
            "corrective": "corrective_action", "preventive": "preventive_action",
            "verification": "verification_results", "problem_description": "problem_description",
            "root cause": "root_cause", "corrective action": "corrective_action",
            "preventive action": "preventive_action",
        }
        detected_field = None
        search_terms = query
        patterns = [
            r"in\s+(\w+)\s+field[:\s]+(.+?)(?:\s+search|$)",
            r"(.+?)\s+inside\s+(.+?)(?:\s+search|$)",
            r"(\w+)\s+field[:\s]+(.+)",
            r"search\s+(\w+)\s+for\s+(.+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                field_hint = match.group(1).strip()
                search_terms = match.group(2).strip()
                for key, field in field_patterns.items():
                    if key in field_hint and field in vector_targets:
                        detected_field = field
                        self.log(f"🎯 Field detected: '{field}'")
                        break
                if detected_field:
                    break
        if not detected_field:
            self.log("ℹ️ Field not specified; using general search")
        return {
            "target_field": detected_field,
            "search_terms": search_terms,
            "original_query": query,
            "use_field_filtering": detected_field is not None,
        }

    def retrieve_with_field_priority(self, query_info: Dict, index, embed_model, top_k: int):
        retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
        nodes = retriever.retrieve(query_info["search_terms"])
        target_field = query_info["target_field"]
        if target_field:
            self.log(f"🎯 Field-based prioritisation: {target_field}")
            for node in nodes:
                meta = self.extract_metadata(node)
                text = safe_get_text_from_node(node)
                if f"**{target_field.upper()}**" in text:
                    field_value = meta.get(target_field, "")
                    if field_value and str(field_value).strip():
                        orig = getattr(node, "score", 0.5)
                        node.score = min(1.0, orig * 1.5)
                        self.log(f"   ⬆️ Boost: {meta.get('capa_id','?')} {orig:.3f}→{node.score:.3f}")
        return nodes

    def filter_by_field_content(self, nodes: List, target_field: str = None) -> List:
        if not target_field:
            return nodes
        filtered = [n for n in nodes if str(self.extract_metadata(n).get(target_field, "")).strip()]
        self.log(f"🔍 Field filter: {len(nodes)} → {len(filtered)} node")
        return filtered

    def _apply_capa_filters(self, nodes: List) -> List:
        """Apply all active CAPA filters to a node list."""
        result = []
        for n in nodes:
            meta = self.extract_metadata(n)
            if self.status_filter.get() and meta.get("capa_status") != self.status_filter.get():
                continue
            if self.department_filter.get() and meta.get("department") != self.department_filter.get():
                continue
            if self.risk_filter.get() > 0:
                try:
                    if int(meta.get("risk_priority_number", 0)) < self.risk_filter.get():
                        continue
                except (ValueError, TypeError):
                    continue
            if self.problem_category_filter.get() and meta.get("problem_category") != self.problem_category_filter.get():
                continue
            if self.repeated_filter.get() and meta.get("repeated_issue") != self.repeated_filter.get():
                continue
            if self.age_filter.get() > 0:
                try:
                    if int(meta.get("capa_age_days", 0)) > self.age_filter.get():
                        continue
                except (ValueError, TypeError):
                    continue
            result.append(n)
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Query entry point
    # ──────────────────────────────────────────────────────────────────────────

    def cancel_query(self):
        self._cancel_requested = True
        self.log("⏹ Cancel request sent...")
        self.cancel_button.config(state=tk.DISABLED)

    def run_query(self):
        q = self.query_box.get("1.0", tk.END).strip()
        if not q:
            messagebox.showerror("Error", "Please enter a query.")
            return

        self.start_button.config(state=tk.DISABLED, text="🔄 Processing...")
        self.cancel_button.config(state=tk.NORMAL)
        self.cross_pattern_button.config(state=tk.DISABLED)
        self.export_button.config(state=tk.DISABLED)
        self._cancel_requested = False
        self._analysis_results = []
        self.sel_texts = []

        self.response_box.delete("1.0", tk.END)
        self.debug_box.delete("1.0", tk.END)
        self.metadata_box.delete("1.0", tk.END)

        self._query_thread = threading.Thread(target=self._query_worker, args=(q,), daemon=True)
        self._query_thread.start()

    # ──────────────────────────────────────────────────────────────────────────
    # Worker thread — retrieval
    # ──────────────────────────────────────────────────────────────────────────

    def _query_worker(self, q: str):
        try:
            query_info = self.parse_query_target(q)
            self.log(f"🔍 Query analizi: field={query_info['target_field']}, terms='{query_info['search_terms']}'")

            mode = self.retrieval_mode.get()
            self.log(f"🔬 Retrieval Mode: {mode.upper()}")
            self.root.after(0, self._set_progress, 5, "Loading model...")

            if query_info["use_field_filtering"]:
                header = f"🎯 Alan Bazlı Arama: {query_info['target_field']}\n🔍 Terms: {query_info['search_terms']}\n"
            else:
                header = f"🔍 Genel Arama: {q}\n"
            header += f"🔬 Mode: {mode.upper()}\n{'='*60}\n\n"
            self.root.after(0, self._append_response, header)

            # Active filter summary
            filters_used = []
            if self.status_filter.get():          filters_used.append(f"Status: {self.status_filter.get()}")
            if self.department_filter.get():      filters_used.append(f"Dept: {self.department_filter.get()}")
            if self.risk_filter.get() > 0:        filters_used.append(f"Min Risk: {self.risk_filter.get()}")
            if self.problem_category_filter.get(): filters_used.append(f"Cat: {self.problem_category_filter.get()}")
            if self.repeated_filter.get():        filters_used.append(f"Repeated: {self.repeated_filter.get()}")
            if self.age_filter.get() > 0:         filters_used.append(f"Max Age: {self.age_filter.get()}d")
            if filters_used:
                self.log(f"🔍 Active filters: {', '.join(filters_used)}")

            embed_model = self.ensure_embed_model()
            if self._cancel_requested:
                return

            # DB / Index
            db_path = self.current_db_path.get()
            selected_coll = self.collection_selector.get() or "rag_collection"
            self.log(f"🗄️ ChromaDB: {db_path} / {selected_coll}")
            self.root.after(0, self._set_progress, 15, "DB connection...")

            client = chromadb.PersistentClient(path=db_path)
            coll = client.get_or_create_collection(selected_coll)
            self.log(f"📊 Collection size: {coll.count()}")
            if coll.count() == 0:
                self.root.after(0, lambda: messagebox.showerror("Error", f"{selected_coll} collection is empty."))
                return

            vector_store = ChromaVectorStore(chroma_collection=coll)
            storage_ctx = StorageContext.from_defaults(vector_store=vector_store, persist_dir=db_path)
            self.log("📇 Loading index...")
            try:
                index = load_index_from_storage(storage_ctx, embed_model=embed_model)
                self.log("✅ Index loaded from storage")
            except Exception:
                index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
                self.log("⚠️ Index built from vector store")

            if self._cancel_requested:
                return

            top_k = self.similarity_top_k.get()
            dense_candidates = []
            bm25_candidates  = []

            # ── Dense retrieval ───────────────────────────────────────────────
            if mode in ("dense", "hybrid"):
                self.log(f"⚡ Dense retrieval (top_k={top_k})...")
                self.root.after(0, self._set_progress, 30, "Dense retrieval...")

                dense_nodes = self.retrieve_with_field_priority(query_info, index, embed_model, top_k)
                if query_info["use_field_filtering"]:
                    dense_nodes = self.filter_by_field_content(dense_nodes, query_info["target_field"])
                dense_nodes = self._apply_capa_filters(dense_nodes)
                self.log(f"✅ Dense: {len(dense_nodes)} node (filtre sonrası)")

                dense_scores = []
                for n in dense_nodes:
                    try:
                        text = safe_get_text_from_node(n)
                        if text and len(text.strip()) > 10:
                            meta = self.extract_metadata(n)
                            boost = 1.3 if (query_info["use_field_filtering"] and
                                            query_info["search_terms"].lower() in
                                            str(meta.get(query_info["target_field"], "")).lower()) else 1.0
                            score = getattr(n, "score", 0.5) * boost
                            dense_scores.append(score)
                            dense_candidates.append({
                                "text": text.strip(), "meta": meta, "type": "dense",
                                "raw_score": score, "normalized_score": score,
                                "source_weight": 1.0 - self.bm25_weight.get() if mode == "hybrid" else 1.0,
                                "field_match": query_info["use_field_filtering"],
                            })
                    except Exception as e:
                        self.log(f"⚠️ Dense node hatası: {e}")

                if dense_scores:
                    lo, hi = min(dense_scores), max(dense_scores)
                    rng = hi - lo if hi != lo else 1.0
                    for i, c in enumerate(dense_candidates):
                        c["normalized_score"] = (dense_scores[i] - lo) / rng
                        c["final_score"] = c["normalized_score"] * c["source_weight"]

            # ── BM25 retrieval ────────────────────────────────────────────────
            if mode in ("bm25", "hybrid"):
                try:
                    docstore_count = len(storage_ctx.docstore.docs) if hasattr(storage_ctx, "docstore") else 0
                    if BM25_AVAILABLE and docstore_count > 0:
                        self.log(f"🔤 BM25 retrieval (top_k={top_k})...")
                        self.root.after(0, self._set_progress, 40, "BM25 retrieval...")
                        bm25 = BM25Retriever.from_defaults(docstore=storage_ctx.docstore, similarity_top_k=top_k)
                        bm25_nodes = self._apply_capa_filters(bm25.retrieve(query_info["search_terms"]))

                        bm25_scores = []
                        for n in bm25_nodes:
                            try:
                                text = safe_get_text_from_node(n)
                                if text and len(text.strip()) > 10:
                                    meta = self.extract_metadata(n)
                                    score = getattr(n, "score", 0.5)
                                    bm25_scores.append(score)
                                    bm25_candidates.append({
                                        "text": text.strip(), "meta": meta, "type": "bm25",
                                        "raw_score": score, "normalized_score": score,
                                        "source_weight": self.bm25_weight.get() if mode == "hybrid" else 1.0,
                                        "field_match": False,
                                    })
                            except Exception as e:
                                self.log(f"⚠️ BM25 node hatası: {e}")

                        if bm25_scores:
                            lo, hi = min(bm25_scores), max(bm25_scores)
                            rng = hi - lo if hi != lo else 1.0
                            for i, c in enumerate(bm25_candidates):
                                c["normalized_score"] = (bm25_scores[i] - lo) / rng
                                c["final_score"] = c["normalized_score"] * c["source_weight"]
                        self.log(f"✅ BM25: {len(bm25_candidates)} candidate")
                    else:
                        if mode == "bm25":
                            self.log("❌ BM25 docstore empty — falling back to dense")
                            mode = "dense"
                        else:
                            self.log("➖ BM25 skipped (docstore empty)")
                except Exception as e:
                    self.log(f"⚠️ BM25 error (skipped): {str(e)[:100]}")

            if self._cancel_requested:
                return

            # ── Merge & dedup ─────────────────────────────────────────────────
            all_candidates = dense_candidates + bm25_candidates
            for c in all_candidates:
                if "final_score" not in c:
                    c["final_score"] = c.get("normalized_score", 0.5) * c.get("source_weight", 0.5)
            all_candidates.sort(key=lambda x: x["final_score"], reverse=True)

            seen = set()
            candidates = []
            for c in all_candidates:
                t = c["text"]
                if t not in seen and len(t.strip()) > 10:
                    seen.add(t)
                    candidates.append(c)
                    if len(candidates) >= top_k:
                        break

            self.log(f"📊 Total unique candidates: {len(candidates)}")
            if mode == "hybrid" and dense_candidates and bm25_candidates:
                avg_d = sum(c["final_score"] for c in dense_candidates) / len(dense_candidates)
                avg_b = sum(c["final_score"] for c in bm25_candidates) / len(bm25_candidates)
                self.log(f"   Dense avg: {avg_d:.3f}, BM25 avg: {avg_b:.3f}")

            if not candidates:
                self.root.after(0, self._append_response, "⚠️ No relevant documents found.\n")
                if query_info["use_field_filtering"]:
                    self.root.after(0, self._append_response,
                                    f"💡 '{query_info['target_field']}' alanında sonuç yok. General search deneyin.\n")
                return

            # ── Batch embeddings ──────────────────────────────────────────────
            self.log("🧮 Computing embeddings (batch)...")
            self.root.after(0, self._set_progress, 50, "Embedding...")
            self.current_query_emb = embed_model.get_query_embedding(query_info["search_terms"])

            try:
                cand_embs = embed_model.get_text_embedding_batch(
                    [c["text"][:1000] for c in candidates], show_progress=False
                )
            except Exception:
                self.log("⚠️ Batch embedding failed, computing one by one...")
                cand_embs = []
                for c in candidates:
                    try:
                        cand_embs.append(embed_model.get_text_embedding(c["text"][:1000]))
                    except Exception:
                        cand_embs.append([0.0] * 1024)

            if self._cancel_requested:
                return

            # ── MMR ───────────────────────────────────────────────────────────
            max_k = self.max_contexts.get()
            lambda_val = self.relevance_lambda.get()
            self.log(f"🎯 MMR selection (k={max_k}, λ={lambda_val})...")
            self.root.after(0, self._set_progress, 60, "MMR selection...")

            sel_idxs = mmr_select(self.current_query_emb, cand_embs, k=max_k, lambda_val=lambda_val)
            if not sel_idxs:
                sims = [cos_sim(self.current_query_emb, e) for e in cand_embs]
                sel_idxs = list(np.argsort(sims)[::-1][:max_k])

            self.sel_texts = [candidates[i] for i in sel_idxs]
            self.sel_texts = self.pack_contexts_dynamically(self.sel_texts, max_tokens=3000)
            self.log(f"✅ {len(self.sel_texts)} contexts selected")

            if mode == "hybrid":
                dense_sel = sum(1 for c in self.sel_texts if c["type"] == "dense")
                bm25_sel  = sum(1 for c in self.sel_texts if c["type"] == "bm25")
                self.log(f"   Dense={dense_sel}, BM25={bm25_sel}")

            # Metadata summary
            meta_lines = [f"🎯 Selected {len(self.sel_texts)} CAPA | Mode: {mode.upper()}\n"]
            for i, c in enumerate(self.sel_texts):
                meta = c["meta"]
                cid    = meta.get("capa_id", "N/A")
                status = meta.get("capa_status", "N/A")
                icon   = "⚡" if c["type"] == "dense" else "🔤"
                fm     = "🎯" if c.get("field_match") else "  "
                meta_lines.append(f"  {icon}{fm}{i+1}. ID:{cid} | Status:{status}\n")
            self.root.after(0, self._update_metadata, "".join(meta_lines))

            # ── Refine loop ───────────────────────────────────────────────────
            self._refine_loop(q, self.sel_texts, query_info)

        except Exception as exc:
            self.log(f"❌ Error: {exc}\n{traceback.format_exc()[:300]}")
            self.root.after(0, lambda: messagebox.showerror("Error", str(exc)))
        finally:
            self.root.after(0, self._reset_ui)

    # ──────────────────────────────────────────────────────────────────────────
    # Refine loop
    # ──────────────────────────────────────────────────────────────────────────

    def _refine_loop(self, q: str, sel_texts: List[Dict], query_info: Dict):
        """
        Processes each CAPA context sequentially.
        First context → initial structured analysis.
        Subsequent contexts → refine / update if new information is found.
        Final answer is the best accumulated analysis.
        """
        total = len(sel_texts)
        current_answer = None
        self._analysis_results = []

        self.root.after(0, self._append_response,
                        f"🔄 {total} CAPA kaydı üzerinde Refine analizi başlatılıyor...\n\n")

        for i, cand in enumerate(sel_texts):
            if self._cancel_requested:
                self.log("⏹ Cancel — refine durduruldu.")
                self.root.after(0, self._append_response, "\n⏹ Kullanıcı tarafından iptal edildi.\n")
                break

            meta    = cand["meta"]
            capa_id = meta.get("capa_id", f"KAYIT_{i+1}")
            status  = meta.get("capa_status", "N/A")
            dept    = meta.get("department", "N/A")
            risk    = meta.get("risk_priority_number", "N/A")
            severity = meta.get("severity_level", "N/A")
            repeated = meta.get("repeated_issue", "N/A")
            age      = meta.get("capa_age_days", "N/A")

            context = cand["text"]
            if len(context) > 3000:
                context = context[:3000] + "\n[...text truncated]"

            progress = 60 + (i / total) * 35
            label = f"CAPA {i+1}/{total}: {capa_id}"
            self.root.after(0, self._set_progress, progress, label)

            # Update metadata box with current record
            meta_text = (
                f"🔄 İşleniyor: CAPA {i+1}/{total}\n"
                f"📋 ID: {capa_id} | 📊 Status: {status}\n"
                f"👥 Dept: {dept} | ⚠️ Risk: {risk} | 🚨 Severity: {severity}\n"
                f"🔄 Repeated: {repeated} | 📅 Age: {age} days\n"
            )
            if cand.get("field_match"):
                meta_text += f"🎯 Alan eşleşmesi: {query_info['target_field']}\n"
            self.root.after(0, self._update_metadata, meta_text)

            self.log(f"🤖 LLM çağrısı: CAPA {i+1}/{total} ({capa_id}), {len(context)} karakter")

            field_highlight = ""
            if query_info["use_field_filtering"]:
                fv = meta.get(query_info["target_field"], "")
                if fv:
                    field_highlight = f"\n🎯 **{query_info['target_field'].upper()}** içeriği:\n{str(fv)[:300]}\n"

            # Build prompt
            if current_answer is None:
                prompt = (
                    "You are an expert quality-management analyst with experience in CAPA, "
                    "NCR, 8D, and deviation records. Analyse the case using only the context "
                    "given below.\n\n"
                    f"**CAPA record {i+1}/{total}:**\n"
                    f"ID: {capa_id} | Status: {status} | Department: {dept} | Risk: {risk}\n"
                    f"{field_highlight}\n"
                    f"{context}\n\n"
                    f"**Question:** {query_info['original_query']}\n"
                    + (f"**Target field:** {query_info['target_field']}\n" if query_info["use_field_filtering"] else "") +
                    "\nProduce an analysis in the following structure:\n"
                    "📋 **SUMMARY:** (2–3 sentences)\n"
                    "🔍 **ROOT-CAUSE ANALYSIS:**\n"
                    "⚠️ **RISK ASSESSMENT:**\n"
                    "✅ **CORRECTIVE ACTIONS:**\n"
                    "💡 **RECOMMENDATIONS:**\n"
                )
            else:
                prompt = (
                    f"Current analysis:\n{current_answer[:1500]}\n\n"
                    f"---\nNew CAPA record {i+1}/{total}:\n"
                    f"ID: {capa_id} | Status: {status} | Department: {dept} | Risk: {risk}\n"
                    f"{field_highlight}\n{context}\n\n"
                    f"**Question:** {query_info['original_query']}\n\n"
                    "If this new record adds information, patterns, or corrections to the "
                    "current analysis, return the updated analysis (same structure). "
                    "If there is nothing new to add, return exactly: NO_CHANGE"
                )

            refine_status = "error"
            try:
                answer = (query_lmstudio_chat(
                    self.server_url.get(), self.model_name.get(), prompt, timeout=180
                ) or "").strip()

                if current_answer is None:
                    current_answer = answer
                    refine_status = "initial answer"
                elif "NO_CHANGE" in answer.upper() or "DEGISIKLIK_YOK" in answer.upper():
                    refine_status = "no change"
                else:
                    current_answer = answer
                    refine_status = "updated"

                self.log(f"✅ CAPA {i+1}: {refine_status}")
                self.root.after(0, self._append_response,
                                f"  [{i+1}/{total}] {capa_id}: {refine_status}\n")

            except Exception as e:
                self.log(f"❌ LLM error (CAPA {i+1}): {e}")
                self.root.after(0, self._append_response,
                                f"  [{i+1}/{total}] {capa_id}: LLM error — {str(e)[:80]}\n")

            # Store for export
            self._analysis_results.append({
                "capa_id":        capa_id,
                "status":         status,
                "department":     dept,
                "risk":           risk,
                "severity":       severity,
                "repeated_issue": repeated,
                "age_days":       age,
                "source_type":    cand["type"],
                "field_match":    "Yes" if cand.get("field_match") else "No",
                "refine_status":  refine_status,
                "query":          q,
                "llm_answer":     current_answer or "",
                "timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

        # Final answer
        if current_answer:
            final_text = (
                f"\n{'='*60}\n"
                f"🏁 Final CAPA analysis ({len(sel_texts)} records reviewed)\n"
                f"{'-'*60}\n"
                f"{current_answer}\n"
                f"{'-'*60}\n"
            )
        else:
            final_text = "\n⚠️ No answer obtained from any context.\n"

        self.root.after(0, self._append_response, final_text)
        self.root.after(0, self._set_progress, 100, "Completed")
        self.log("✅ Refine analysis completed")

    # ──────────────────────────────────────────────────────────────────────────
    # Cross-pattern analysis
    # ──────────────────────────────────────────────────────────────────────────

    def run_cross_pattern(self):
        """Launch cross-pattern analysis over all retrieved records."""
        if not self.sel_texts:
            messagebox.showerror("Error", "Please run a search first.")
            return
        if len(self.sel_texts) < 2:
            messagebox.showwarning("Warning", "Cross-pattern analysis requires at least 2 CAPA records.")
            return

        self.start_button.config(state=tk.DISABLED)
        self.cross_pattern_button.config(state=tk.DISABLED)
        self.cancel_button.config(state=tk.NORMAL)
        self._cancel_requested = False

        threading.Thread(target=self._cross_pattern_worker, daemon=True).start()

    def _cross_pattern_worker(self):
        try:
            records_text = ""
            for i, cand in enumerate(self.sel_texts):
                meta = cand["meta"]
                cid  = meta.get("capa_id", f"RECORD_{i+1}")
                records_text += (
                    f"\n--- RECORD {i+1} (ID: {cid}) ---\n"
                    f"Status: {meta.get('capa_status','N/A')} | "
                    f"Dept: {meta.get('department','N/A')} | "
                    f"Risk: {meta.get('risk_priority_number','N/A')}\n"
                    f"{cand['text'][:600]}\n"
                )

            prompt = (
                f"You are an expert quality-management analyst. Analyse the following "
                f"{len(self.sel_texts)} quality records (CAPA, NCR, 8D, deviation) and "
                f"identify cross-record patterns.\n\n"
                f"**QUALITY RECORDS:**\n{records_text}\n"
                f"**USER QUERY:** {self.current_query}\n\n"
                "Report the following patterns in English (always cite the record IDs you "
                "refer to):\n\n"
                "## 🔗 1. SHARED ROOT CAUSES\n"
                "Records that originate from the same hidden root cause but manifest in "
                "different departments or different failure modes. Which records share the "
                "same root cause?\n\n"
                "## 🔄 2. SIMILAR-LOOKING FAILURES, DIFFERENT CAUSES\n"
                "Records with different root causes that produce similar-looking failures. "
                "Is the surface similarity misleading?\n\n"
                "## 📊 3. SYSTEMIC PATTERNS\n"
                "Recurring issues, high-risk areas, chronic problems in specific "
                "departments, systemic weaknesses.\n\n"
                "## 💡 4. SYSTEMIC PREVENTIVE-ACTION RECOMMENDATIONS\n"
                "Based on the detected patterns, what systemic preventive actions would "
                "you recommend? Emphasise links a traditional keyword search would miss."
            )

            self.log(f"🔗 Cross-pattern analysis: {len(self.sel_texts)} records")
            self.root.after(0, self._append_response,
                            f"\n{'='*60}\n🔗 Cross-Pattern Analysis ({len(self.sel_texts)} CAPA records)\n{'='*60}\n")

            answer = query_lmstudio_chat(
                self.server_url.get(), self.model_name.get(), prompt, timeout=300
            )
            self.root.after(0, self._append_response, (answer or "") + f"\n{'='*60}\n")
            self.log("✅ Cross-pattern analizi tamamlandı")

        except Exception as e:
            self.log(f"❌ Cross-pattern hatası: {e}")
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.root.after(0, self._reset_ui)

    # ──────────────────────────────────────────────────────────────────────────
    # Export results
    # ──────────────────────────────────────────────────────────────────────────

    def export_results(self):
        """Export analysis results to Excel or CSV."""
        if not self._analysis_results:
            messagebox.showwarning("Warning", "No results to export. Please run a search first.")
            return
        if not PANDAS_AVAILABLE:
            messagebox.showerror("Error", "Export requires pandas.\npip install pandas openpyxl")
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV (UTF-8)", "*.csv"), ("All files", "*.*")],
            initialfile=f"capa_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        )
        if not save_path:
            return
        try:
            df = pd.DataFrame(self._analysis_results)
            # Friendly column order
            col_order = ["timestamp", "query", "capa_id", "status", "department", "risk",
                         "severity", "repeated_issue", "age_days", "source_type", "field_match",
                         "refine_status", "llm_answer"]
            df = df[[c for c in col_order if c in df.columns]]

            if save_path.lower().endswith(".csv"):
                df.to_csv(save_path, index=False, encoding="utf-8-sig")
            else:
                with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                    df.to_excel(writer, index=False, sheet_name="CAPA Analysis")
                    ws = writer.sheets["CAPA Analysis"]
                    # Auto-width for readability
                    for col in ws.columns:
                        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
                        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 80)

            self.log(f"✅ Results exported: {save_path}")
            messagebox.showinfo("Success", f"Results saved:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Export error:\n{e}")


def main():
    root = tk.Tk()
    app = RAGApp(root)  # noqa: F841

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TProgressbar",
                    background=COL_BLUE, troughcolor=BG_ENTRY,
                    borderwidth=0, lightcolor=COL_BLUE, darkcolor=COL_BLUE)

    root.mainloop()


if __name__ == "__main__":
    main()
