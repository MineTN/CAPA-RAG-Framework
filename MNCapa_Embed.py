"""
MNCapa Embed - Document Embedding Module (Module 2)

Reads Excel-exported quality records (CAPA, NCR, 8D, deviation reports,
or any structured quality documentation) and other document types, converts
them into vector embeddings using HuggingFace sentence transformers, and
stores them in ChromaDB for semantic retrieval.

Part of the CAPA RAG Framework v1.0
Repository: https://github.com/MineTN/capa-rag-framework
"""
import os
import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox, ttk
from pathlib import Path
import threading
import time
import json
from typing import List, Set, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import snapshot_download

import chromadb
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Document
)
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# Excel support
try:
    import pandas as pd
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-large"

class DocumentEmbeddingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📚 MNCapa Embed - Document Embedding System")
        self.root.configure(bg="#2E3440")
        self.root.geometry("900x700")
        
        # Variables
        self.chroma_dir = tk.StringVar(value="./chroma_db")
        self.embed_model_path = tk.StringVar(value="./models")
        self.collection_name = tk.StringVar(value="rag_collection")
        self.chunk_size = tk.IntVar(value=1024)
        self.chunk_overlap = tk.IntVar(value=200)
        self.download_dir = tk.StringVar(value="./models")
        
        # CAPA Variables
        self.doc_type = tk.StringVar(value="doc")  # "capa" or "doc"
        self.capa_config_path = tk.StringVar(value="capa_config.json")
        self.capa_config: Dict[str, Any] = {}
        self.vector_targets = []
        
        # Document paths
        self.document_paths: List[str] = []
        self.supported_extensions: Set[str] = {'.txt', '.docx', '.doc', '.md', '.rtf', '.html', '.htm', '.xls', '.xlsx', '.pdf'}
        
        # Processing state
        self.is_processing = False
        self.processing_thread = None
        self._cancel_requested = False

        # Download state
        self.is_downloading = False
        
        self.create_widgets()
        
        # Initial CAPA config load
        self.load_capa_config()
        
        # Show Excel warning if not available
        if not EXCEL_AVAILABLE:
            self.log("⚠️ UYARI: pandas yüklü değil. Excel desteği için 'pip install pandas openpyxl' çalıştırın.")
    
    def load_capa_config(self):
        """Load CAPA config from JSON file."""
        try:
            config_path = Path(self.capa_config_path.get())
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    self.capa_config = json.load(f)
                self.vector_targets = self.capa_config.get("vector_targets", [])
                self.log(f"✅ CAPA config yüklendi: {config_path}")
                return True
            else:
                self.log(f"⚠️ Config dosyası bulunamadı: {config_path}")
                return False
        except Exception as e:
            self.log(f"❌ Config yükleme hatası: {e}")
            return False
    
    def generate_collection_name(self, doc_type: str, timestamp: str = None) -> str:
        """Generate collection name with prefix (capa_ or doc_)."""
        prefix = "capa_" if doc_type == "capa" else "doc_"
        if timestamp:
            return f"{prefix}{self.collection_name.get()}_{timestamp}_collection"
        else:
            return f"{prefix}{self.collection_name.get()}_collection"
        
    def create_widgets(self):
        # Main container with padding
        main_frame = tk.Frame(self.root, bg="#2E3440", padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Settings Frame
        settings_frame = tk.LabelFrame(
            main_frame, 
            text="⚙️ Ayarlar",
            font=("Arial", 12, "bold"),
            bg="#3B4252", 
            fg="#ECEFF4",
            padx=10,
            pady=10
        )
        settings_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Chroma DB Directory
        self.create_path_selector(
            settings_frame, 
            "🗄️ ChromaDB Kayıt Yeri:", 
            self.chroma_dir, 
            self.browse_chroma_dir,
            0
        )
        
        # Embedding Model Path
        self.create_path_selector(
            settings_frame, 
            "🔎 Embedding Model Yolu:", 
            self.embed_model_path, 
            self.browse_embed_model,
            1
        )
        
        # Collection Name
        tk.Label(
            settings_frame, 
            text="📁 Koleksiyon Adı:",
            bg="#3B4252", 
            fg="#ECEFF4"
        ).grid(row=2, column=0, sticky="w", pady=5)
        
        tk.Entry(
            settings_frame, 
            textvariable=self.collection_name, 
            width=60,
            bg="#434C5E",
            fg="#ECEFF4",
            insertbackground="#ECEFF4"
        ).grid(row=2, column=1, sticky="ew", padx=(10, 0))
        
        # Reload Config Button
        tk.Button(
            settings_frame, 
            text="🔄 Config Yenile",
            command=self.load_capa_config,
            bg="#5E81AC",
            fg="#ECEFF4",
            width=15
        ).grid(row=2, column=2, padx=(5, 0))
        
        # Yeni Model İndir Butonu
        self.create_button(
            settings_frame,
            "🆕 Yeni Model İndir",
            self.open_model_download_window,
            "#88C0D0"
        ).grid(row=2, column=3, padx=(5, 0))
        
        # Advanced Settings
        advanced_frame = tk.Frame(settings_frame, bg="#3B4252")
        advanced_frame.grid(row=3, column=0, columnspan=4, sticky="ew", pady=10)
        
        tk.Label(
            advanced_frame, 
            text="📏 Chunk Boyutu:",
            bg="#3B4252", 
            fg="#ECEFF4"
        ).grid(row=0, column=0, sticky="w")
        
        tk.Scale(
            advanced_frame,
            from_=256, 
            to=2048, 
            orient=tk.HORIZONTAL,
            variable=self.chunk_size,
            length=200,
            bg="#3B4252",
            fg="#ECEFF4",
            troughcolor="#434C5E",
            activebackground="#5E81AC"
        ).grid(row=0, column=1, padx=10)
        
        tk.Label(
            advanced_frame, 
            text="🔄 Chunk Overlap:",
            bg="#3B4252", 
            fg="#ECEFF4"
        ).grid(row=0, column=2, sticky="w", padx=(20, 0))
        
        tk.Scale(
            advanced_frame,
            from_=50, 
            to=500, 
            orient=tk.HORIZONTAL,
            variable=self.chunk_overlap,
            length=200,
            bg="#3B4252",
            fg="#ECEFF4",
            troughcolor="#434C5E",
            activebackground="#5E81AC"
        ).grid(row=0, column=3, padx=10)
        
        # Doc Type Selection
        doc_type_frame = tk.Frame(settings_frame, bg="#3B4252")
        doc_type_frame.grid(row=4, column=0, columnspan=4, sticky="ew", pady=10)
        
        tk.Label(
            doc_type_frame, 
            text="📋 Doc Tipi:",
            bg="#3B4252", 
            fg="#ECEFF4"
        ).pack(side=tk.LEFT)
        
        tk.Radiobutton(
            doc_type_frame, 
            text="CAPA / NCR / 8D", 
            variable=self.doc_type, 
            value="capa", 
            bg="#3B4252", 
            fg="#ECEFF4", 
            selectcolor="#5E81AC"
        ).pack(side=tk.LEFT, padx=5)
        
        tk.Radiobutton(
            doc_type_frame, 
            text="Standart Doc", 
            variable=self.doc_type, 
            value="doc", 
            bg="#3B4252", 
            fg="#ECEFF4", 
            selectcolor="#5E81AC"
        ).pack(side=tk.LEFT, padx=5)
        
        # Config Path Selector
        self.create_path_selector(
            settings_frame, 
            "⚙️ CAPA Config:", 
            self.capa_config_path, 
            self.browse_config,
            5
        )
        
        settings_frame.columnconfigure(1, weight=1)
        
        # Documents Frame
        docs_frame = tk.LabelFrame(
            main_frame, 
            text="📄 Dökümanlar",
            font=("Arial", 12, "bold"),
            bg="#3B4252", 
            fg="#ECEFF4",
            padx=10,
            pady=10
        )
        docs_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        # Document buttons
        button_frame = tk.Frame(docs_frame, bg="#3B4252")
        button_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.create_button(
            button_frame,
            "📁 Klasör Ekle",
            self.add_directory,
            "#5E81AC"
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.create_button(
            button_frame,
            "📄 Dosya Ekle", 
            self.add_files,
            "#5E81AC"
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.create_button(
            button_frame,
            "🗑️ Temizle",
            self.clear_documents,
            "#BF616A"
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.create_button(
            button_frame,
            "📊 İstatistik",
            self.show_stats,
            "#D08770"
        ).pack(side=tk.LEFT)
        
        # Document list
        list_frame = tk.Frame(docs_frame, bg="#3B4252")
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        self.doc_listbox = tk.Listbox(
            list_frame,
            bg="#434C5E",
            fg="#ECEFF4",
            selectbackground="#5E81AC",
            selectforeground="#ECEFF4",
            font=("Consolas", 10)
        )
        self.doc_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(list_frame, command=self.doc_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.doc_listbox.config(yscrollcommand=scrollbar.set)
        
        # Processing Frame
        process_frame = tk.Frame(main_frame, bg="#2E3440")
        process_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            process_frame,
            variable=self.progress_var,
            mode='determinate',
            length=400
        )
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        # Cancel button
        self.cancel_button = self.create_button(
            process_frame,
            "⏹ İptal",
            self.cancel_processing,
            "#BF616A"
        )
        self.cancel_button.pack(side=tk.RIGHT, padx=(0, 10))
        self.cancel_button.config(state=tk.DISABLED)

        # Process button
        self.process_button = self.create_button(
            process_frame,
            "🚀 Embedding Başlat",
            self.start_processing,
            "#A3BE8C"
        )
        self.process_button.pack(side=tk.RIGHT)
        
        # Log Frame
        log_frame = tk.LabelFrame(
            main_frame,
            text="📋 İşlem Logları",
            font=("Arial", 12, "bold"),
            bg="#3B4252",
            fg="#ECEFF4",
            padx=10,
            pady=10
        )
        log_frame.pack(fill=tk.X)
        
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=12,
            bg="#434C5E",
            fg="#ECEFF4",
            insertbackground="#ECEFF4",
            font=("Consolas", 9)
        )
        self.log_text.pack(fill=tk.X)
        
        # Context menu for document list
        self.create_context_menu()
        
    def create_path_selector(self, parent, label_text, var, command, row):
        tk.Label(
            parent, 
            text=label_text,
            bg="#3B4252", 
            fg="#ECEFF4"
        ).grid(row=row, column=0, sticky="w", pady=5)
        
        tk.Entry(
            parent, 
            textvariable=var, 
            width=60,
            bg="#434C5E",
            fg="#ECEFF4",
            insertbackground="#ECEFF4"
        ).grid(row=row, column=1, sticky="ew", padx=(10, 0))
        
        tk.Button(
            parent, 
            text="📁",
            command=command,
            bg="#5E81AC",
            fg="#ECEFF4",
            width=3
        ).grid(row=row, column=2, padx=(5, 0))
        
    def create_button(self, parent, text, command, color):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg="#ECEFF4",
            font=("Arial", 10, "bold"),
            padx=15,
            pady=5,
            relief=tk.FLAT,
            cursor="hand2"
        )
        
    def create_context_menu(self):
        self.context_menu = tk.Menu(self.root, tearoff=0, bg="#3B4252", fg="#ECEFF4")
        self.context_menu.add_command(label="🗑️ Seçili Öğeyi Sil", command=self.remove_selected_document)
        self.context_menu.add_command(label="👁️ Dosya Yolunu Göster", command=self.show_file_path)
        
        self.doc_listbox.bind("<Button-3>", self.show_context_menu)
        
    def show_context_menu(self, event):
        try:
            self.context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()
            
    def browse_chroma_dir(self):
        directory = filedialog.askdirectory(initialdir="./chroma_db")
        if directory:
            self.chroma_dir.set(directory)
            
    def browse_embed_model(self):
        directory = filedialog.askdirectory(initialdir="./models")
        if directory:
            self.embed_model_path.set(directory)
    
    def browse_config(self):
        file = filedialog.askopenfilename(initialdir=".", filetypes=[("JSON", "*.json")])
        if file:
            self.capa_config_path.set(file)
            self.load_capa_config()
            
    def add_directory(self):
        directory = filedialog.askdirectory()
        if directory:
            self.log(f"📁 Klasör eklendi: {directory}")
            self.scan_directory(directory)
            self.update_document_list()
            
    def add_files(self):
        filetypes = [
            ("Tüm Desteklenen", "*.txt;*.docx;*.doc;*.md;*.rtf;*.html;*.htm;*.xls;*.xlsx;*.pdf"),
            ("Text Dosyaları", "*.txt"),
            ("Word Dosyaları", "*.docx;*.doc"),
            ("Excel Dosyaları", "*.xls;*.xlsx"),
            ("PDF Dosyaları", "*.pdf"),
            ("Markdown", "*.md"),
            ("HTML Dosyaları", "*.html;*.htm"),
            ("Tüm Dosyalar", "*.*")
        ]
        
        files = filedialog.askopenfilenames(filetypes=filetypes)
        if files:
            added_count = 0
            excel_count = 0
            for file_path in files:
                if file_path not in self.document_paths:
                    ext = Path(file_path).suffix.lower()
                    if ext in self.supported_extensions:
                        self.document_paths.append(file_path)
                        added_count += 1
                        if ext in ['.xls', '.xlsx']:
                            excel_count += 1
                    else:
                        self.log(f"⚠️ Desteklenmeyen dosya türü: {file_path}")
            
            if excel_count > 0:
                self.log(f"📊 {excel_count} Excel dosyası eklendi")
                if self.doc_type.get() == "capa":
                    self.log("🔍 Kalite Kaydı modu (CAPA/NCR/8D): Excel dosyaları yapılandırılmış kayıt formatında işlenecek")
                else:
                    self.log("⚠️ Excel Format Uyarısı: Her satır ayrı bir kayıt olarak işlenecektir.")
                    self.log("   Beklenen format: Başlık satırı + veri satırları (ID, Tarih, Problem, Çözüm vb.)")
                        
            self.log(f"📄 Toplam {added_count} dosya eklendi")
            self.update_document_list()
            
    def scan_directory(self, directory):
        path = Path(directory)
        added_count = 0
        excel_count = 0
        
        for file_path in path.rglob("*"):
            if file_path.is_file():
                ext = file_path.suffix.lower()
                if ext in self.supported_extensions:
                    file_str = str(file_path)
                    if file_str not in self.document_paths:
                        self.document_paths.append(file_str)
                        added_count += 1
                        if ext in ['.xls', '.xlsx']:
                            excel_count += 1
        
        if excel_count > 0:
            self.log(f"📊 {excel_count} Excel dosyası bulundu")
            if self.doc_type.get() == "capa":
                self.log("🔍 Kalite Kaydı modu (CAPA/NCR/8D): Excel dosyaları yapılandırılmış kayıt formatında işlenecek")
            else:
                self.log("⚠️ Excel Format Uyarısı: Her satır ayrı bir kayıt olarak işlenecektir.")
                        
        self.log(f"🔍 {directory} klasöründen {added_count} dosya bulundu")
        
    def clear_documents(self):
        if self.document_paths:
            result = messagebox.askyesno("Onay", "Tüm dökümanları listeden kaldırmak istediğinize emin misiniz?")
            if result:
                self.document_paths.clear()
                self.update_document_list()
                self.log("🗑️ Tüm dökümanlar temizlendi")
                
    def remove_selected_document(self):
        selection = self.doc_listbox.curselection()
        if selection:
            index = selection[0]
            removed_path = self.document_paths.pop(index)
            self.update_document_list()
            self.log(f"🗑️ Kaldırıldı: {Path(removed_path).name}")
            
    def show_file_path(self):
        selection = self.doc_listbox.curselection()
        if selection:
            index = selection[0]
            file_path = self.document_paths[index]
            messagebox.showinfo("Dosya Yolu", file_path)
            
    def update_document_list(self):
        self.doc_listbox.delete(0, tk.END)
        for i, path in enumerate(self.document_paths):
            file_name = Path(path).name
            file_size = self.get_file_size(path)
            ext = Path(path).suffix.lower()
            icon = "📊" if ext in ['.xls', '.xlsx'] else "📄"
            display_text = f"{i+1:3d}. {icon} {file_name} ({file_size})"
            self.doc_listbox.insert(tk.END, display_text)
            
    def get_file_size(self, path):
        try:
            size = Path(path).stat().st_size
            if size < 1024:
                return f"{size}B"
            elif size < 1024 * 1024:
                return f"{size/1024:.1f}KB"
            else:
                return f"{size/(1024*1024):.1f}MB"
        except OSError:
            return "?MB"
            
    def show_stats(self):
        total_files = len(self.document_paths)
        total_size = 0
        ext_counts = {}
        
        for path in self.document_paths:
            try:
                total_size += Path(path).stat().st_size
                ext = Path(path).suffix.lower()
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
            except OSError:
                pass
                
        size_mb = total_size / (1024 * 1024)
        
        stats_text = f"""📊 Döküman İstatistikleri:
        
📄 Toplam Dosya: {total_files}
💾 Toplam Boyut: {size_mb:.1f} MB
📋 Doc Tipi: {'CAPA / NCR / 8D' if self.doc_type.get() == 'capa' else 'Standart Doc'}
        
📁 Dosya Türleri:"""
        
        for ext, count in sorted(ext_counts.items()):
            icon = "📊" if ext in ['.xls', '.xlsx'] else "📄"
            stats_text += f"\n  {icon} {ext}: {count} dosya"
            
        messagebox.showinfo("İstatistikler", stats_text)
        
    def log(self, message):
        timestamp = time.strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        print(formatted_message)
        # root.after() is thread-safe; schedules the widget update on the main loop
        self.root.after(0, self._log_to_widget, formatted_message)

    def _log_to_widget(self, text):
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)
        
    def open_model_download_window(self):
        if self.is_downloading:
            messagebox.showwarning("Uyarı", "Zaten indirme işlemi devam ediyor.")
            return

        win = tk.Toplevel(self.root)
        win.title("Yeni Model İndir")
        win.geometry("760x180")
        win.configure(bg="#2E3440")
        win.transient(self.root)
        win.grab_set()
        
        tk.Label(win, text=f"Model Adı (örnek: {DEFAULT_EMBED_MODEL}):", bg="#2E3440", fg="#ECEFF4").grid(row=0, column=0, sticky="w", padx=10, pady=(10, 2))
        model_entry = tk.Entry(win, width=50, bg="#434C5E", fg="#ECEFF4", insertbackground="#ECEFF4")
        model_entry.insert(0, DEFAULT_EMBED_MODEL)
        model_entry.grid(row=0, column=1, padx=10, pady=(10, 2))

        tk.Label(win, text="Saklama Klasörü (model burada kaydedilecek):", bg="#2E3440", fg="#ECEFF4").grid(row=1, column=0, sticky="w", padx=10, pady=(6,2))
        folder_entry = tk.Entry(win, width=40, bg="#434C5E", fg="#ECEFF4", insertbackground="#ECEFF4")
        folder_entry.grid(row=1, column=1, padx=10, pady=(6,2))
        folder_entry.insert(0, self.download_dir.get())
        
        def browse_folder():
            folder = filedialog.askdirectory(initialdir="./models")
            if folder:
                folder_entry.delete(0, tk.END)
                folder_entry.insert(0, folder)
        browse_button = tk.Button(win, text="📁", command=browse_folder, bg="#5E81AC", fg="#ECEFF4", width=3)
        browse_button.grid(row=1, column=2, padx=5, pady=(6,2))

        status_label = tk.Label(win, text="", bg="#2E3440", fg="#ECEFF4")
        status_label.grid(row=3, column=0, columnspan=3, padx=10, pady=(6,2))

        def download_action():
            model_name = model_entry.get().strip()
            save_folder = folder_entry.get().strip()
            if not model_name:
                messagebox.showwarning("Uyarı", "Model adı giriniz.")
                return
            if not save_folder:
                messagebox.showwarning("Uyarı", "Saklama klasörü seçiniz.")
                return

            model_folder_name = model_name.replace("/", "-")
            target_dir = os.path.join(save_folder, model_folder_name)
            target_dir = target_dir.replace("\\", "/")

            if os.path.exists(target_dir):
                messagebox.showwarning("Uyarı", f"{model_folder_name} zaten bu klasörde mevcut.")
                return

            def do_download():
                try:
                    self.is_downloading = True
                    status_label.config(text="İndiriliyor... (bu işlem uzun sürebilir)")
                    self.log(f"⬇️ Model indiriliyor: {model_name} -> {target_dir}")
                    snapshot_download(repo_id=model_name, local_dir=target_dir, local_dir_use_symlinks=False)
                    self.log(f"✅ Model indirildi: {target_dir}")
                    self.embed_model_path.set(target_dir)
                    self.root.after(0, lambda: messagebox.showinfo(
                        "Başarılı", 
                        f"Model indirildi ve {target_dir} içine kaydedildi.\nEmbedding yolu otomatik güncellendi.",
                        parent=win
                    ))
                    status_label.config(text="İndirme tamamlandı.")
                    self.root.after(0, win.destroy)
                except Exception as e:
                    self.log(f"❌ Model indirme hatası: {e}")
                    self.root.after(0, lambda: messagebox.showerror("Hata", f"Model indirilirken hata oluştu:\n{e}", parent=win))
                    status_label.config(text="İndirme başarısız.")
                finally:
                    self.is_downloading = False

            t = threading.Thread(target=do_download, daemon=True)
            t.start()

        download_btn = tk.Button(win, text="İndir", command=download_action, bg="#A3BE8C", fg="#ECEFF4")
        download_btn.grid(row=2, column=1, pady=12)

    def create_smart_summary(self, text: str, field_name: str) -> str:
        """Create intelligent summary based on field type"""
        if not text or not isinstance(text, str):
            return str(text) if text else ""
        
        stopwords = {'the', 've', 'bir', 'bu', 'şu', 'veya', 'ile', 'için', 'and', 'or', 'but', 'the', 'a', 'an'}
        words = text.lower().split()
        important_words = [w for w in words if w not in stopwords and len(w) > 3]
        
        if field_name == "problem_description":
            sentences = text.split('.')
            first_sentence = sentences[0] if sentences else text[:100]
            keywords = ' | '.join(important_words[:5]) if important_words else text[:50]
            return f"{first_sentence}. Keywords: {keywords}"
        
        elif field_name == "root_cause":
            causes = [w for w in important_words if any(x in w for x in ['fail', 'error', 'wrong', 'lack', 'miss', 'defect'])]
            cause_text = ' '.join(causes[:3]) if causes else ' '.join(important_words[:3])
            return f"Root cause: {cause_text}"
        
        elif field_name == "corrective_action":
            actions = [w for w in words if w in ['implement', 'update', 'train', 'revise', 'add', 'remove', 'fix', 'correct', 'improve']]
            action_text = ' '.join(actions[:3]) if actions else ' '.join(important_words[:3])
            return f"Actions: {action_text}"
        
        else:
            return ' '.join(important_words[:10]) if important_words else text[:100]

    def validate_excel_format(self, file_path: str) -> bool:
        """
        Excel dosyasının beklenen formatta olup olmadığını kontrol et.
        Returns: True if valid, False otherwise
        """
        try:
            df = pd.read_excel(file_path, nrows=1)
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            
            column_mapping = self.capa_config.get("capa_format", {})
            
            if not column_mapping:
                self.log("⚠️ Config'de capa_format bulunamadı!")
                return False
            
            expected_cols = set(column_mapping.keys())
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            
            if missing:
                self.log(f"❌ Excel format hatası - Eksik kolonlar: {missing}")
                self.log(f"   Beklenen: {sorted(expected_cols)}")
                self.log(f"   Bulunan: {sorted(actual_cols)}")
                return False
            
            extra = actual_cols - expected_cols
            if extra:
                self.log(f"ℹ️ Excel'de fazladan kolonlar var (sorun değil): {extra}")
            
            self.log(f"✅ Excel format doğrulandı: {Path(file_path).name}")
            self.log(f"   Kolon sayısı: {len(actual_cols)}, Eşleşen: {len(expected_cols)}")
            return True
    
        except Exception as e:
            self.log(f"❌ Format kontrol hatası: {e}")
            import traceback
            self.log(traceback.format_exc()[:300])
            return False

    def read_capa_excel(self, file_path: str) -> List[Document]:
        """
        Read CAPA Excel using config mapping with semantic compression.
        Each row becomes one Document with summarized text and full metadata.
        """
        if not EXCEL_AVAILABLE:
            self.log(f"⚠️ pandas yüklü değil, CAPA Excel atlandı: {file_path}")
            return []
    
        if not self.validate_excel_format(file_path):
            self.log(f"❌ Excel format uyumsuz, dosya atlandı: {file_path}")
            messagebox.showwarning(
                "Format Uyarısı",
                f"Excel dosyası beklenen formatta değil:\n{Path(file_path).name}\n\n"
                "Lütfen config.json'daki kolon isimlerinin Excel'deki header'larla eşleştiğinden emin olun."
            )
            return []
    
        documents = []
        file_name = Path(file_path).name
        column_mapping = self.capa_config.get("capa_format", {})
    
        try:
            excel_file = pd.ExcelFile(file_path)
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
            
                if df.empty:
                    self.log(f"⚠️ Boş sayfa atlandı: {sheet_name}")
                    continue
            
                df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            
                for idx, row in df.iterrows():
                    if row.isna().all():
                        continue
                
                    metadata = {
                        "source": file_path, 
                        "file_name": file_name, 
                        "sheet_name": sheet_name, 
                        "row_number": int(idx + 2),
                        "file_type": "capa_excel"
                    }
                
                    for excel_col, field_info in column_mapping.items():
                        db_field = field_info.get("db_field")
                        raw_value = row.get(excel_col, None)
                    
                        if pd.isna(raw_value):
                            if field_info.get("type") == "integer":
                                metadata[db_field] = 0
                            elif field_info.get("type") == "float":
                                metadata[db_field] = 0.0
                            elif field_info.get("type") == "json":
                                metadata[db_field] = []
                            else:
                                metadata[db_field] = ""
                        else:
                            if field_info.get("type") == "date" and isinstance(raw_value, (pd.Timestamp, datetime)):
                                metadata[db_field] = raw_value.strftime("%Y-%m-%d")
                            elif field_info.get("type") == "integer":
                                try:
                                    metadata[db_field] = int(raw_value)
                                except:
                                    metadata[db_field] = 0
                            elif field_info.get("type") == "float":
                                try:
                                    metadata[db_field] = float(raw_value)
                                except:
                                    metadata[db_field] = 0.0
                            elif field_info.get("type") == "json":
                                if isinstance(raw_value, str):
                                    try:
                                        metadata[db_field] = json.loads(raw_value) if raw_value.strip() else []
                                    except:
                                        metadata[db_field] = [x.strip() for x in str(raw_value).split(",") if x.strip()]
                                else:
                                    metadata[db_field] = []
                            else:
                                metadata[db_field] = str(raw_value).strip()
                
                    embedding_parts = []
                    for target in self.vector_targets:
                        if target in metadata and metadata[target]:
                            raw_text = str(metadata[target])
                            if raw_text and raw_text.strip():
                                if len(raw_text) > 500:
                                    summary = self.create_smart_summary(raw_text, target)
                                    embedding_parts.append(f"**{target.upper()}**: {summary}")
                                else:
                                    embedding_parts.append(f"**{target.upper()}**: {raw_text}")
                
                    if not embedding_parts:
                        self.log(f"⚠️ Satır {idx+2} atlandı: Hiçbir vector_target alanı dolu değil")
                        continue
                
                    capa_id = metadata.get('capa_id', metadata.get('id', f'ROW{idx+2}'))
                    full_text = f"CAPA #{capa_id}\n" + "\n".join(embedding_parts)
                
                    doc = Document(text=full_text, metadata=metadata)
                    documents.append(doc)
            
                self.log(f"✅ {sheet_name}: {len([d for d in documents if d.metadata.get('sheet_name') == sheet_name])} CAPA satırı işlendi")
        
            self.log(f"📊 CAPA Excel toplam: {len(documents)} satır - {file_name}")
            return documents
    
        except Exception as e:
            self.log(f"❌ CAPA Excel okuma hatası {file_name}: {str(e)}")
            import traceback
            self.log(traceback.format_exc()[:500])
            return []

    def read_excel_as_documents(self, file_path: str) -> List[Document]:
        """
        Overload: If doc_type == "capa", use read_capa_excel(); else fallback to standard.
        """
        if self.doc_type.get() == "capa":
            return self.read_capa_excel(file_path)
        else:
            if not EXCEL_AVAILABLE:
                self.log(f"⚠️ pandas yüklü değil, Excel dosyası atlandı: {file_path}")
                return []
            
            documents = []
            file_name = Path(file_path).name
            
            try:
                excel_file = pd.ExcelFile(file_path)
                
                for sheet_name in excel_file.sheet_names:
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                    
                    if df.empty:
                        self.log(f"⚠️ Boş sayfa atlandı: {sheet_name} in {file_name}")
                        continue
                    
                    for idx, row in df.iterrows():
                        row_text_parts = [f"📊 Excel Dosyası: {file_name}"]
                        row_text_parts.append(f"📑 Sayfa: {sheet_name}")
                        row_text_parts.append(f"📍 Satır: {idx + 2}")
                        row_text_parts.append("")
                        
                        for col_name, value in row.items():
                            if pd.isna(value):
                                continue
                            if isinstance(value, (pd.Timestamp, datetime)):
                                value = value.strftime("%Y-%m-%d")
                            row_text_parts.append(f"{col_name}: {value}")
                        
                        row_text = "\n".join(row_text_parts)
                        
                        doc = Document(
                            text=row_text,
                            metadata={
                                "source": file_path,
                                "file_name": file_name,
                                "sheet_name": sheet_name,
                                "row_number": int(idx + 2),
                                "file_type": "excel"
                            }
                        )
                        documents.append(doc)
                    
                    self.log(f"✅ {sheet_name}: {len(df)} satır işlendi")
                
                self.log(f"📊 Excel toplam: {len(documents)} satır döküman oluşturuldu - {file_name}")
                
            except Exception as e:
                self.log(f"❌ Excel okuma hatası {file_name}: {str(e)[:150]}")
            
            return documents

    def backup_existing_collection(self, db_path: Path, collection_name: str):
        """Backup existing collection before rebuild"""
        try:
            client = chromadb.PersistentClient(path=str(db_path))
            existing = client.get_collection(collection_name)
            
            backup_dir = db_path / f"backup_{collection_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            backup_dir.mkdir(exist_ok=True)
            
            all_data = existing.get()
            with open(backup_dir / "metadata.json", 'w', encoding='utf-8') as f:
                json.dump({
                    'ids': all_data['ids'],
                    'metadatas': all_data['metadatas'],
                    'documents': all_data['documents'],
                    'collection_name': collection_name,
                    'backup_time': datetime.now().isoformat()
                }, f, ensure_ascii=False, indent=2)
            
            self.log(f"✅ Backup oluşturuldu: {backup_dir}")
            return True
        except Exception as e:
            self.log(f"⚠️ Backup başarısız (devam ediliyor): {e}")
            return False

    def start_processing(self):
        if self.is_processing:
            self.log("⚠️ Zaten bir işlem devam ediyor!")
            return
            
        if not self.document_paths:
            messagebox.showerror("Hata", "Lütfen önce döküman ekleyin!")
            return
            
        if not self.embed_model_path.get().strip():
            messagebox.showerror("Hata", "Lütfen embedding model yolunu belirtin!")
            return
            
        embed_path = Path(self.embed_model_path.get())
        if not embed_path.exists():
            messagebox.showerror("Hata", f"Embedding model yolu bulunamadı: {embed_path}")
            return
            
        has_excel = any(Path(p).suffix.lower() in ['.xls', '.xlsx'] for p in self.document_paths)
        if has_excel and not EXCEL_AVAILABLE:
            result = messagebox.askyesno(
                "Uyarı", 
                "Excel dosyaları tespit edildi ancak pandas yüklü değil.\n"
                "Excel dosyaları atlanacak. Devam etmek istiyor musunuz?\n\n"
                "Excel desteği için: pip install pandas openpyxl"
            )
            if not result:
                return
            
        self.is_processing = True
        self.process_button.config(text="⏸️ İşleniyor...", state=tk.DISABLED)
        
        self.processing_thread = threading.Thread(target=self.process_documents)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
    def process_documents(self):
        try:
            self.log("🚀 Embedding işlemi başlatılıyor...")
            if self.doc_type.get() == "capa":
                self.log(f"🔍 CAPA modu aktif - Config: {self.capa_config_path.get()}")
                if self.vector_targets:
                    self.log(f"🎯 Vector Targets: {', '.join(self.vector_targets)}")
            
            valid_docs = []
            for path in self.document_paths:
                if Path(path).exists():
                    valid_docs.append(path)
                else:
                    self.log(f"⚠️ Dosya bulunamadı: {path}")
                    
            if not valid_docs:
                self.log("❌ Geçerli dosya bulunamadı!")
                return
                
            self.log(f"📄 {len(valid_docs)} dosya işlenecek")
            self.progress_var.set(10)
            
            self.log("📂 Dökümanlar yükleniyor...")
            documents = []
            excel_row_count = 0
            
            for i, doc_path in enumerate(valid_docs):
                try:
                    ext = Path(doc_path).suffix.lower()
                    
                    if ext in ['.xls', '.xlsx']:
                        if self.doc_type.get() == "capa":
                            excel_docs = self.read_capa_excel(doc_path)
                            documents.extend(excel_docs)
                            excel_row_count += len(excel_docs)
                            self.log(f"✅ CAPA Excel yüklendi: {Path(doc_path).name} ({len(excel_docs)} CAPA)")
                        else:
                            excel_docs = self.read_excel_as_documents(doc_path)
                            documents.extend(excel_docs)
                            excel_row_count += len(excel_docs)
                    else:
                        reader = SimpleDirectoryReader(input_files=[doc_path])
                        docs = reader.load_data()
                        documents.extend(docs)
                        self.log(f"✅ Yüklendi: {Path(doc_path).name} ({len(docs)} döküman)")
                    
                    progress = 10 + (i + 1) / len(valid_docs) * 20
                    self.progress_var.set(progress)
                    
                except Exception as e:
                    self.log(f"❌ Yüklenemedi {Path(doc_path).name}: {str(e)[:100]}")
                    
            if not documents:
                self.log("❌ Hiç döküman yüklenemedi!")
                return
                
            self.log(f"✅ Toplam {len(documents)} döküman yüklendi")
            if excel_row_count > 0:
                self.log(f"📊 Excel'den {excel_row_count} satır döküman oluşturuldu")
            self.progress_var.set(30)
            
            self.log("✂️ Dökümanlar chunk'lara bölünüyor...")
            
            excel_docs = [d for d in documents if d.metadata.get("file_type") == "capa_excel" or d.metadata.get("file_type") == "excel"]
            other_docs = [d for d in documents if d.metadata.get("file_type") != "capa_excel" and d.metadata.get("file_type") != "excel"]
            
            nodes = []
            
            if excel_docs:
                from llama_index.core.schema import TextNode
                for doc in excel_docs:
                    node = TextNode(
                        text=doc.text,
                        metadata=doc.metadata
                    )
                    nodes.append(node)
                self.log(f"📊 Excel: {len(excel_docs)} satır direkt node olarak eklendi (chunking atlandı)")
            
            if other_docs:
                node_parser = SimpleNodeParser.from_defaults(
                    chunk_size=self.chunk_size.get(),
                    chunk_overlap=self.chunk_overlap.get()
                )
                other_nodes = node_parser.get_nodes_from_documents(other_docs)
                nodes.extend(other_nodes)
                self.log(f"📄 Diğer dosyalar: {len(other_nodes)} chunk oluşturuldu")
            
            total_chunks = len(nodes)
            self.log(f"📦 Toplam {total_chunks} chunk/node hazır")
            self.progress_var.set(40)
            
            self.log("🔎 Embedding model yükleniyor...")
            embed_model = HuggingFaceEmbedding(
                model_name=self.embed_model_path.get(),
            )
            self.log("✅ Embedding model hazır")
            self.progress_var.set(50)
            
            self.log("🗄️ ChromaDB ayarlanıyor...")
            base_chroma_dir = Path(self.chroma_dir.get())
            base_chroma_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                em_path = Path(self.embed_model_path.get())
                sanitized_model = em_path.name if em_path.name else self.embed_model_path.get()
            except Exception:
                sanitized_model = self.embed_model_path.get()
            sanitized_model = sanitized_model.replace("/", "-")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_chroma_dir = base_chroma_dir / f"{sanitized_model}-{timestamp}"
            run_chroma_dir.mkdir(parents=True, exist_ok=True)
            
            self.log(f"📁 Yeni Chroma DB klasörü oluşturuldu: {run_chroma_dir}")
            
            chroma_client = chromadb.PersistentClient(path=str(run_chroma_dir))
            collection_name = self.generate_collection_name(self.doc_type.get(), timestamp)
            
            if run_chroma_dir.exists():
                self.backup_existing_collection(run_chroma_dir, collection_name)
            
            try:
                chroma_client.delete_collection(collection_name)
                self.log("🗑️ Mevcut koleksiyon temizlendi")
            except Exception:
                pass
                
            chroma_collection = chroma_client.get_or_create_collection(collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            self.log(f"📁 Collection: {collection_name}")
            self.progress_var.set(60)
            
            self.log("⚙️ Index oluşturuluyor (batch processing)...")
            
            batch_size = 50
            num_threads = 4
            
            self.log(f"📊 Batch processing: {batch_size} nodes/batch, {num_threads} threads")
            
            for i in range(0, len(nodes), batch_size):
                batch = nodes[i:i+batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(nodes) // batch_size) + 1
                self.log(f"🔧 Embedding batch {batch_num}/{total_batches}")
                
                with ThreadPoolExecutor(max_workers=num_threads) as executor:
                    embeddings = list(executor.map(
                        lambda n: embed_model.get_text_embedding(n.get_content()), 
                        batch
                    ))
                
                for node, embedding in zip(batch, embeddings):
                    node.embedding = embedding
                
                progress = 60 + (i / len(nodes)) * 20
                self.progress_var.set(progress)
            
            index = VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=False
            )
            
            self.progress_var.set(80)
            
            self.log("💾 Index kaydediliyor...")
            index.storage_context.persist(persist_dir=str(run_chroma_dir))
            
            self.progress_var.set(100)
            
            excel_file_count = sum(1 for p in valid_docs if Path(p).suffix.lower() in ['.xls', '.xlsx'])
            other_file_count = len(valid_docs) - excel_file_count
            
            self.log("🎉 Embedding işlemi başarıyla tamamlandı!")
            self.log(f"📌 ChromaDB (oluşturulan): {run_chroma_dir}")
            self.log(f"📌 Koleksiyon: {collection_name}")
            self.log(f"📌 Toplam dosya: {len(valid_docs)} ({excel_file_count} Excel, {other_file_count} diğer)")
            self.log(f"📌 Toplam chunk/node: {total_chunks}")
            if excel_row_count > 0:
                self.log(f"📊 Excel satırları: {excel_row_count} adet")
            
            doc_type_text = "CAPA / NCR / 8D" if self.doc_type.get() == "capa" else "Standart Döküman"
            success_msg = (
                f"Embedding işlemi tamamlandı!\n\n"
                f"📋 Doc Tipi: {doc_type_text}\n"
                f"📄 İşlenen dosya: {len(valid_docs)} adet\n"
            )
            if excel_file_count > 0:
                success_msg += f"📊 Excel dosyası: {excel_file_count} adet ({excel_row_count} satır)\n"
            if other_file_count > 0:
                success_msg += f"📄 Diğer dosya: {other_file_count} adet\n"
            success_msg += (
                f"📦 Oluşturulan chunk/node: {total_chunks} adet\n"
                f"📏 Chunk boyutu: {self.chunk_size.get()} karakter\n"
                f"🔄 Chunk overlap: {self.chunk_overlap.get()} karakter\n"
                f"📁 Kayıt yeri: {run_chroma_dir}\n"
                f"🏷️ Koleksiyon: {collection_name}\n"
                f"⚡ Optimizasyonlar: Semantic Compression + Multi-threaded Embedding"
            )
            
            self.root.after(0, lambda: messagebox.showinfo("Başarılı", success_msg))
            
        except Exception as e:
            error_msg = f"❌ Hata oluştu: {str(e)}"
            self.log(error_msg)
            import traceback
            self.log(traceback.format_exc())
            self.root.after(0, lambda: messagebox.showerror("Hata", error_msg))
            
        finally:
            self.is_processing = False
            self.root.after(0, self.reset_process_button)
            
    def reset_process_button(self):
        self.process_button.config(text="🚀 Embedding Başlat", state=tk.NORMAL)
        self.progress_var.set(0)


def main():
    root = tk.Tk()
    app = DocumentEmbeddingGUI(root)
    
    style = ttk.Style()
    style.theme_use('clam')
    style.configure("TProgressbar", 
                   background='#A3BE8C',
                   troughcolor='#434C5E',
                   borderwidth=0,
                   lightcolor='#A3BE8C',
                   darkcolor='#A3BE8C')
    
    root.mainloop()


if __name__ == "__main__":
    main()
