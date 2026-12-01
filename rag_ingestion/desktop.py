"""Tkinter desktop interface for selecting and ingesting local documents."""

import logging
import queue
import threading
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .config import IngestionConfig
from .engine import RAGEngine, configure_logging

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm", ".csv"}


def _format_size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return "{:.1f} {}".format(size, unit) if unit != "B" else "{} B".format(size_bytes)
        size /= 1024
    return "{:.1f} TB".format(size)


def process_ingestion_queue(
    paths: Sequence[str],
    engine_factory: Callable[[], RAGEngine],
    emit: Callable[[Dict], None],
) -> None:
    """Ingest selected files one at a time and emit worker-safe UI events."""
    total = len(paths)
    added_chunks = 0
    failed_files = 0
    emit({"type": "started", "total": total})
    try:
        engine = engine_factory()
    except Exception as exc:
        LOGGER.exception("Could not initialize the RAG engine")
        for index, path in enumerate(paths, 1):
            emit(
                {
                    "type": "file_error",
                    "index": index,
                    "total": total,
                    "path": path,
                    "error": "Could not initialize the ingestion engine: {}".format(exc),
                }
            )
        emit({"type": "complete", "added_chunks": 0, "failed_files": total})
        return

    for index, path in enumerate(paths, 1):
        emit({"type": "file_started", "index": index, "total": total, "path": path})
        try:
            chunks = engine.ingest_paths([path])
        except Exception as exc:
            failed_files += 1
            LOGGER.exception("Could not ingest %s", path)
            emit(
                {
                    "type": "file_error",
                    "index": index,
                    "total": total,
                    "path": path,
                    "error": str(exc),
                }
            )
        else:
            added_chunks += chunks
            emit(
                {
                    "type": "file_done",
                    "index": index,
                    "total": total,
                    "path": path,
                    "chunks": chunks,
                }
            )
    emit(
        {
            "type": "complete",
            "added_chunks": added_chunks,
            "failed_files": failed_files,
        }
    )


class IngestionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("RAG Document Ingestion")
        self.root.geometry("1020x700")
        self.root.minsize(760, 540)

        self.events = queue.Queue()
        self.files: Dict[str, int] = {}
        self.worker = None
        self.config_path = self._default_config_path()
        self.config = self._load_config(self.config_path)

        self._configure_style()
        self._build_ui()
        self.root.after(100, self._drain_events)

    @staticmethod
    def _default_config_path():
        candidate = Path.cwd() / "rag_ingestion" / "config.example.yaml"
        return candidate if candidate.is_file() else None

    @staticmethod
    def _load_config(path):
        if path is not None:
            return IngestionConfig.from_yaml(str(path))
        return IngestionConfig()

    def _configure_style(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8))
        style.configure("Treeview", rowheight=30)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=(24, 20))
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 18))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Add documents to your knowledge base", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            header,
            text="Choose files to extract, chunk, and index them for RAG search.",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.config_button = ttk.Button(header, text="Choose config…", command=self._choose_config)
        self.config_button.grid(
            row=0, column=1, rowspan=2, padx=(16, 0)
        )

        config_frame = ttk.Frame(outer)
        config_frame.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        config_frame.columnconfigure(1, weight=1)
        ttk.Label(config_frame, text="Configuration").grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.config_label = ttk.Label(
            config_frame,
            text=str(self.config_path) if self.config_path else "Built-in defaults",
            style="Subtitle.TLabel",
        )
        self.config_label.grid(row=0, column=1, sticky="ew")
        self.index_label = ttk.Label(
            config_frame,
            text="Index: {}".format(self.config.index_path),
            style="Subtitle.TLabel",
        )
        self.index_label.grid(row=1, column=1, sticky="w", pady=(3, 0))

        toolbar = ttk.Frame(outer)
        toolbar.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(toolbar, text="Selected files", style="Section.TLabel").pack(side=tk.LEFT)
        self.file_count_label = ttk.Label(toolbar, text="0 files", style="Subtitle.TLabel")
        self.file_count_label.pack(side=tk.LEFT, padx=(10, 0))
        self.add_button = ttk.Button(toolbar, text="Add files…", command=self._add_files)
        self.add_button.pack(side=tk.RIGHT)
        self.remove_button = ttk.Button(
            toolbar, text="Remove selected", command=self._remove_selected
        )
        self.remove_button.pack(side=tk.RIGHT, padx=(0, 8))
        self.clear_button = ttk.Button(toolbar, text="Clear", command=self._clear_files)
        self.clear_button.pack(side=tk.RIGHT, padx=(0, 8))

        table_frame = ttk.Frame(outer)
        table_frame.grid(row=3, column=0, sticky="nsew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        columns = ("name", "size", "status")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended")
        self.table.heading("name", text="File")
        self.table.heading("size", text="Size")
        self.table.heading("status", text="Status")
        self.table.column("name", width=560, anchor="w")
        self.table.column("size", width=100, anchor="e")
        self.table.column("status", width=200, anchor="w")
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.table.tag_configure("error", foreground="#b42318")
        self.table.tag_configure("done", foreground="#18794e")

        bottom = ttk.Frame(outer)
        bottom.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        bottom.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(bottom, text="Select one or more files to begin.")
        self.status_label.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate", length=180)
        self.progress.grid(row=0, column=1, padx=(12, 12))
        self.start_button = ttk.Button(
            bottom,
            text="Start ingestion",
            style="Primary.TButton",
            command=self._start_ingestion,
        )
        self.start_button.grid(row=0, column=2)

        ttk.Label(
            outer,
            text="Supported: TXT, Markdown, PDF, DOCX, HTML, CSV. Large files are processed in the background, one at a time.",
            style="Subtitle.TLabel",
            wraplength=950,
        ).grid(row=5, column=0, sticky="w", pady=(12, 0))

    def _choose_config(self):
        selected = filedialog.askopenfilename(
            title="Choose RAG configuration",
            filetypes=[("YAML configuration", "*.yaml *.yml"), ("All files", "*.*")],
        )
        if not selected:
            return
        try:
            config = self._load_config(Path(selected))
        except Exception as exc:
            messagebox.showerror("Configuration error", str(exc), parent=self.root)
            return
        self.config_path = Path(selected)
        self.config = config
        self.config_label.configure(text=str(self.config_path))
        self._refresh_index_label()
        self.status_label.configure(text="Configuration loaded.")

    def _refresh_index_label(self):
        self.index_label.configure(text="Index: {}".format(self.config.index_path))

    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select documents",
            filetypes=[
                ("Supported documents", "*.txt *.md *.markdown *.pdf *.docx *.html *.htm *.csv"),
                ("All files", "*.*"),
            ],
        )
        added = 0
        for selected in paths:
            path = str(Path(selected).resolve())
            if Path(path).suffix.lower() not in SUPPORTED_EXTENSIONS:
                messagebox.showwarning(
                    "Unsupported file",
                    "This file type is not supported:\n{}".format(path),
                    parent=self.root,
                )
                continue
            if path in self.files:
                continue
            try:
                size = Path(path).stat().st_size
            except OSError as exc:
                messagebox.showerror("File error", "Could not read file information:\n{}".format(exc))
                continue
            self.files[path] = size
            self.table.insert(
                "",
                tk.END,
                iid=path,
                values=(Path(path).name, _format_size(size), "Ready"),
            )
            added += 1
        self._update_file_count()
        if added:
            self.status_label.configure(text="{} file(s) added to the queue.".format(added))

    def _remove_selected(self):
        for path in self.table.selection():
            self.files.pop(path, None)
            self.table.delete(path)
        self._update_file_count()

    def _clear_files(self):
        for path in self.table.get_children():
            self.table.delete(path)
        self.files.clear()
        self._update_file_count()
        self.status_label.configure(text="File queue cleared.")

    def _update_file_count(self):
        count = len(self.files)
        self.file_count_label.configure(text="{} file{}".format(count, "" if count == 1 else "s"))

    def _set_controls_enabled(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        for button in (
            self.config_button,
            self.add_button,
            self.remove_button,
            self.clear_button,
        ):
            button.configure(state=state)
        self.start_button.configure(state=state)

    def _start_ingestion(self):
        paths = list(self.files)
        if not paths:
            messagebox.showinfo("No files selected", "Add files before starting ingestion.", parent=self.root)
            return
        self._set_controls_enabled(False)
        self.progress.start(12)
        self.status_label.configure(text="Starting ingestion…")
        self.worker = threading.Thread(
            target=process_ingestion_queue,
            args=(paths, lambda: RAGEngine.from_config(self.config), self.events.put),
            name="rag-ingestion-worker",
            daemon=True,
        )
        self.worker.start()

    def _drain_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def _handle_event(self, event):
        event_type = event["type"]
        if event_type == "file_started":
            path = event["path"]
            if self.table.exists(path):
                self.table.set(path, "status", "Processing…")
            self.status_label.configure(
                text="Processing file {} of {}: {}".format(
                    event["index"], event["total"], Path(path).name
                )
            )
        elif event_type == "file_done":
            path = event["path"]
            if self.table.exists(path):
                self.table.set(path, "status", "{} chunk(s) indexed".format(event["chunks"]))
                self.table.item(path, tags=("done",))
        elif event_type == "file_error":
            path = event["path"]
            if self.table.exists(path):
                self.table.set(path, "status", "Failed: {}".format(event["error"]))
                self.table.item(path, tags=("error",))
            LOGGER.error("Ingestion failed for %s: %s", path, event["error"])
        elif event_type == "complete":
            self.progress.stop()
            self._set_controls_enabled(True)
            self.status_label.configure(
                text="Finished: {} chunk(s) indexed; {} file(s) failed.".format(
                    event["added_chunks"], event["failed_files"]
                )
            )
            if event["failed_files"]:
                messagebox.showwarning(
                    "Ingestion finished with errors",
                    "{} file(s) failed. See their status in the list.".format(event["failed_files"]),
                    parent=self.root,
                )


def main():
    configure_logging()
    root = tk.Tk()
    try:
        IngestionApp(root)
    except Exception as exc:
        messagebox.showerror("Could not start the RAG desktop app", str(exc), parent=root)
        root.destroy()
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
