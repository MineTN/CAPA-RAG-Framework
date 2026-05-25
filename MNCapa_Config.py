"""
MNCapa Config - Configuration Generator Module (Module 1)

Reads Excel (or exported spreadsheet) column headers and generates a
JSON configuration file that maps columns to database fields for the
CAPA RAG framework.

Quality records — including CAPA records, NCRs, 8D reports, deviation
records, or any structured quality documentation — may originate from
any QMS, ERP, or other system that can export data to Excel. This tool
works with that exported file.

Part of the CAPA RAG Framework v1.0
Repository: https://github.com/MineTN/capa-rag-framework
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import pandas as pd
import json
import time
from pathlib import Path

# ── Colour palette (matches MNCapa Embed & Query) ─────────────────────────────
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
# ──────────────────────────────────────────────────────────────────────────────


class CapaConfigGenerator:
    """GUI tool for generating CAPA configuration JSON from Excel headers."""

    MAX_REQUIRED_FIELDS = 24
    MAX_VECTOR_FIELDS = 4

    # English display labels → English JSON values.
    # The JSON output uses the right-hand values so that the Embed and Query
    # modules (which check `type == "integer"` etc.) keep working unchanged.
    TYPE_LABEL_TO_VALUE = {
        "Short Text":    "string",
        "Long Text":     "text",
        "Integer":       "integer",
        "Decimal":       "float",
        "Percent":       "percent",
        "Date":          "date",
        "List / JSON":   "json",
    }
    DEFAULT_TYPE_LABEL = "Short Text"

    def __init__(self, root):
        self.root = root
        self.root.title("MNCapa Config - Configuration Generator")
        self.root.geometry("1200x820")
        self.root.configure(bg=BG_MAIN)

        self.excel_path = None
        self.headers = []
        self.field_configs = {}

        self._setup_ui()

    # ──────────────────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────────────────

    def _setup_ui(self):
        """Build the main UI layout."""

        # ── Top bar: file selection ───────────────────────────────────────────
        top_frame = tk.Frame(self.root, bg=BG_MAIN, padx=15, pady=10)
        top_frame.pack(fill=tk.X)

        tk.Label(
            top_frame, text="📂 Excel / CSV File:",
            bg=BG_MAIN, fg=FG_TEXT, font=("Arial", 10)
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.file_label = tk.Label(
            top_frame, text="No file selected",
            bg=BG_MAIN, fg=FG_GRAY, font=("Consolas", 10)
        )
        self.file_label.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        tk.Button(
            top_frame, text="📁 Select File",
            command=self._load_excel,
            bg=COL_BLUE, fg=FG_TEXT,
            font=("Arial", 10, "bold"),
            padx=12, pady=4, relief=tk.FLAT, cursor="hand2"
        ).pack(side=tk.RIGHT, padx=5)

        # ── Counter bar ───────────────────────────────────────────────────────
        info_frame = tk.Frame(self.root, bg=BG_FRAME, padx=15, pady=6)
        info_frame.pack(fill=tk.X)

        self.required_label = tk.Label(
            info_frame,
            text=f"✅ Required: 0/{self.MAX_REQUIRED_FIELDS}",
            bg=BG_FRAME, fg=COL_GREEN, font=("Arial", 10)
        )
        self.required_label.pack(side=tk.LEFT, padx=20)

        self.vector_label = tk.Label(
            info_frame,
            text=f"🎯 Vector: 0/{self.MAX_VECTOR_FIELDS}",
            bg=BG_FRAME, fg=COL_GREEN, font=("Arial", 10)
        )
        self.vector_label.pack(side=tk.LEFT, padx=20)

        tk.Label(
            info_frame,
            text="ℹ️  Quality records (CAPA, NCR, 8D, deviation reports, etc.) can be exported from any QMS or ERP system "
                 "to Excel — this tool works with the exported Excel file.",
            bg=BG_FRAME, fg=COL_CYAN, font=("Arial", 9)
        ).pack(side=tk.LEFT, padx=30)

        # ── Column header row ─────────────────────────────────────────────────
        header_bg = tk.Frame(self.root, bg=BG_MAIN, padx=15, pady=4)
        header_bg.pack(fill=tk.X)

        col_labels = [
            ("Excel Column", 26),
            ("DB Field", 20),
            ("Tip", 15),
            ("Required", 10),
            ("Vector", 10),
            ("Description", 32),
        ]
        for i, (text, width) in enumerate(col_labels):
            tk.Label(
                header_bg, text=text,
                bg=BG_MAIN, fg=COL_CYAN,
                font=("Arial", 9, "bold"), width=width, anchor="w"
            ).grid(row=0, column=i, padx=5, sticky="w")

        # ── Scrollable field area ─────────────────────────────────────────────
        scroll_container = tk.Frame(self.root, bg=BG_MAIN)
        scroll_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        canvas = tk.Canvas(scroll_container, bg=BG_MAIN, highlightthickness=0)
        scrollbar = tk.Scrollbar(scroll_container, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg=BG_MAIN)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Mouse wheel support
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        def _on_mousewheel_linux(event):
            canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_mousewheel_linux)
        canvas.bind_all("<Button-5>", _on_mousewheel_linux)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Bottom action bar ─────────────────────────────────────────────────
        bottom_frame = tk.Frame(self.root, bg=BG_FRAME, padx=15, pady=10)
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM)

        for text, cmd, color in [
            ("💾 Generate JSON", self._generate_json, COL_GREEN),
            ("👁️ Preview",       self._preview_json,  COL_BLUE),
            ("🗑️ Clear",      self._clear_all,      COL_RED),
        ]:
            tk.Button(
                bottom_frame, text=text, command=cmd,
                bg=color, fg=FG_TEXT,
                font=("Arial", 10, "bold"),
                padx=14, pady=5, relief=tk.FLAT, cursor="hand2"
            ).pack(side=tk.LEFT, padx=5)

        # Log area
        self.log_text = scrolledtext.ScrolledText(
            bottom_frame, height=4, width=70,
            bg=BG_ENTRY, fg=FG_GRAY,
            insertbackground=FG_TEXT,
            font=("Consolas", 8)
        )
        self.log_text.pack(side=tk.RIGHT, padx=5)

    # ──────────────────────────────────────────────────────────────────────────
    # File loading
    # ──────────────────────────────────────────────────────────────────────────

    def _load_excel(self):
        """Open file dialog and read column headers from Excel."""
        file_path = filedialog.askopenfilename(
            title="Select Excel / CSV File",
            filetypes=[
                ("Excel files", "*.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        try:
            ext = Path(file_path).suffix.lower()
            if ext == ".csv":
                df = pd.read_csv(file_path, nrows=0)
            else:
                df = pd.read_excel(file_path, nrows=0)

            self.headers = list(df.columns)
            self.excel_path = file_path

            self.file_label.config(
                text=Path(file_path).name, fg=FG_TEXT
            )
            self._create_field_inputs()
            self._log(f"✅ {len(self.headers)} column headers loaded: {Path(file_path).name}")
            self._update_limits_display()

        except Exception as e:
            messagebox.showerror("Error", f"Could not read file:\n{str(e)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Field input rows
    # ──────────────────────────────────────────────────────────────────────────

    def _create_field_inputs(self):
        """Create one configuration row per column."""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.field_configs = {}

        for idx, header in enumerate(self.headers):
            row_bg = BG_ENTRY if idx % 2 == 0 else BG_FRAME
            frame = tk.Frame(self.scrollable_frame, bg=row_bg, pady=3, padx=5)
            frame.pack(fill=tk.X, pady=1)

            # Column 0 – Excel column name
            tk.Label(
                frame, text=header, width=26, anchor="w",
                bg=row_bg, fg=COL_CYAN, font=("Consolas", 9)
            ).grid(row=0, column=0, padx=5, sticky="w")

            # Column 1 – DB field name (auto-suggested)
            db_field = (
                header.lower()
                .replace(" ", "_").replace("/", "_").replace("-", "_")
            )
            db_entry = tk.Entry(frame, width=20, bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT, font=("Consolas", 9))
            db_entry.insert(0, db_field)
            db_entry.grid(row=0, column=1, padx=5, sticky="w")

            # Column 2 – Type dropdown (display labels stored as the keys of
            # TYPE_LABEL_TO_VALUE; the JSON output is the right-hand value).
            type_var = tk.StringVar(value=self.DEFAULT_TYPE_LABEL)
            type_combo = ttk.Combobox(
                frame, textvariable=type_var, width=15,
                values=list(self.TYPE_LABEL_TO_VALUE.keys()),
                state="readonly"
            )
            type_combo.grid(row=0, column=2, padx=20, sticky="w")

            # Column 3 – Required checkbox
            req_container = tk.Frame(frame, bg=row_bg, width=80)
            req_container.grid(row=0, column=3, padx=20, sticky="w")
            req_container.grid_propagate(False)
            required_var = tk.BooleanVar(value=False)
            tk.Checkbutton(
                req_container, variable=required_var,
                bg=row_bg, fg=FG_TEXT,
                selectcolor=COL_BLUE, activebackground=row_bg,
                command=lambda rv=required_var: self._check_required_limit(rv)
            ).pack(anchor="w", padx=15)

            # Column 4 – Vector target checkbox
            vec_container = tk.Frame(frame, bg=row_bg, width=80)
            vec_container.grid(row=0, column=4, padx=20, sticky="w")
            vec_container.grid_propagate(False)
            vector_var = tk.BooleanVar(value=False)
            tk.Checkbutton(
                vec_container, variable=vector_var,
                bg=row_bg, fg=FG_TEXT,
                selectcolor=COL_GREEN, activebackground=row_bg,
                command=lambda vv=vector_var: self._check_vector_limit(vv)
            ).pack(anchor="w", padx=15)

            # Column 5 – Description
            desc_entry = tk.Entry(frame, width=32, bg=BG_ENTRY, fg=FG_GRAY, insertbackground=FG_TEXT, font=("Consolas", 9))
            desc_entry.insert(0, f"{header} field description")
            desc_entry.grid(row=0, column=5, padx=5, sticky="w")

            self.field_configs[header] = {
                "db_field":    db_entry,
                "type":        type_var,
                "required":    required_var,
                "vector":      vector_var,
                "description": desc_entry,
            }

    # ──────────────────────────────────────────────────────────────────────────
    # Limit enforcement
    # ──────────────────────────────────────────────────────────────────────────

    def _count_checked(self, key):
        return sum(1 for w in self.field_configs.values() if w[key].get())

    def _check_required_limit(self, current_var):
        if self._count_checked("required") > self.MAX_REQUIRED_FIELDS:
            messagebox.showwarning(
                "Limit Exceeded",
                f"At most {self.MAX_REQUIRED_FIELDS} fields can be marked as required."
            )
            current_var.set(False)
        self._update_limits_display()

    def _check_vector_limit(self, current_var):
        if self._count_checked("vector") > self.MAX_VECTOR_FIELDS:
            messagebox.showwarning(
                "Limit Exceeded",
                f"At most {self.MAX_VECTOR_FIELDS} fields can be set as vector targets."
            )
            current_var.set(False)
        self._update_limits_display()

    def _update_limits_display(self):
        req_count = self._count_checked("required")
        vec_count = self._count_checked("vector")

        req_color = COL_RED if req_count >= self.MAX_REQUIRED_FIELDS else (COL_ORANGE if req_count >= self.MAX_REQUIRED_FIELDS * 0.8 else COL_GREEN)
        self.required_label.config(
            text=f"✅ Required: {req_count}/{self.MAX_REQUIRED_FIELDS}",
            fg=req_color
        )

        vec_color = COL_RED if vec_count >= self.MAX_VECTOR_FIELDS else (COL_ORANGE if vec_count >= self.MAX_VECTOR_FIELDS * 0.8 else COL_GREEN)
        self.vector_label.config(
            text=f"🎯 Vector: {vec_count}/{self.MAX_VECTOR_FIELDS}",
            fg=vec_color
        )

    # ──────────────────────────────────────────────────────────────────────────
    # JSON building
    # ──────────────────────────────────────────────────────────────────────────

    def _build_config_dict(self):
        capa_format = {}
        vector_targets = []

        for excel_col, widgets in self.field_configs.items():
            db_field    = widgets["db_field"].get()
            type_label  = widgets["type"].get()
            field_type  = self.TYPE_LABEL_TO_VALUE.get(type_label, "string")
            required    = widgets["required"].get()
            is_vector   = widgets["vector"].get()
            description = widgets["description"].get()

            config = {
                "db_field":    db_field,
                "required":    required,
                "type":        field_type,
                "description": description,
            }

            if is_vector:
                config["vector_target"] = True
                vector_targets.append(db_field)

            capa_format[excel_col] = config

        return {
            "capa_format":    capa_format,
            "vector_targets": vector_targets,
            "database_settings": {
                "capa_prefix":       "capa_",
                "doc_prefix":        "doc_",
                "collection_suffix": "_collection",
            },
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Actions
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_json(self):
        if not self.field_configs:
            messagebox.showwarning("Warning", "Please load an Excel file first.")
            return

        output = self._build_config_dict()

        save_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile="capa_config.json",
        )

        if save_path:
            try:
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(output, f, indent=2, ensure_ascii=False)
                self._log(f"✅ Config saved: {save_path}")
                messagebox.showinfo("Success", f"Config file saved:\n{save_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save file:\n{str(e)}")

    def _preview_json(self):
        if not self.field_configs:
            messagebox.showwarning("Warning", "Please load an Excel file first.")
            return

        output = self._build_config_dict()

        preview = tk.Toplevel(self.root)
        preview.title("JSON Preview")
        preview.geometry("750x620")
        preview.configure(bg=BG_MAIN)

        txt = scrolledtext.ScrolledText(
            preview, wrap=tk.WORD, width=88, height=36,
            bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT,
            font=("Consolas", 9)
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(1.0, json.dumps(output, indent=2, ensure_ascii=False))
        txt.config(state=tk.DISABLED)

        tk.Button(
            preview, text="Close", command=preview.destroy,
            bg=COL_RED, fg=FG_TEXT, font=("Arial", 10, "bold"),
            padx=10, pady=4, relief=tk.FLAT, cursor="hand2"
        ).pack(pady=6)

    def _clear_all(self):
        if messagebox.askyesno("Confirm", "Clear all fields?"):
            self.excel_path = None
            self.headers = []
            self.field_configs = {}
            self.file_label.config(text="No file selected", fg=FG_GRAY)
            for widget in self.scrollable_frame.winfo_children():
                widget.destroy()
            self._update_limits_display()
            self._log("🗑️ All fields cleared.")

    def _log(self, message):
        ts = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {message}\n")
        self.log_text.see(tk.END)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TCombobox",
                    fieldbackground=BG_ENTRY,
                    background=BG_ENTRY,
                    foreground=FG_TEXT,
                    arrowcolor=FG_TEXT)
    style.map("TCombobox", fieldbackground=[("readonly", BG_ENTRY)])

    app = CapaConfigGenerator(root)
    root.mainloop()


if __name__ == "__main__":
    main()
