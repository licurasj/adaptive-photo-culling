"""Rate a folder from the window: model, memory and preset choice, the run, and a view of memory.

A run is the command line `python -m photocull.pipeline FOLDER --data ... --backend ...
--model ... --memory ...` started as a separate process; the window reads its printed lines
(the import line, one line per photo, the summary) and its exit code. Compiling memory is
`python -m photocull.memory --data ... compile ...` the same way. So the window sends exactly
what the command line sends: the preset is saved to the store when it is chosen (as
`python -m photocull.memory use` and `preset` do) and the run gets no preset options. The zoom
choice is always passed as `--require-detail`, so the window never relies on its default.

Environment:
    PHOTOCULL_GEMINI_KEY_FILE   the Gemini key file, passed on to the child process only. The
                                window never reads it and never shows its path.
    PHOTOCULL_GEMMA_LOCK        optional: a claim file for the local GPU. When set, a Gemma run
                                or compile creates it (one line: who, what, estimate, start),
                                and deletes it when the process ends, adding the line with its
                                end time to gemma-log.txt beside it. When the file already
                                exists, nothing starts.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionComboBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from photocull.memory import housekeeping as hk
from photocull.memory.rules import active_rules, folder_key
from photocull.pipeline.prompt import WARNINGS
from photocull.ui import theme

KEY_FILE_ENV = "PHOTOCULL_GEMINI_KEY_FILE"
GPU_CLAIM_ENV = "PHOTOCULL_GEMMA_LOCK"
GPU_LOG_NAME = "gemma-log.txt"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_TIMEOUT = 2.0  # seconds; the check runs off the UI thread
SECONDS_PER_PHOTO = 5  # for the claim's estimate (measured on the local GPU)
COMPILE_MINUTES = 3  # the claim's estimate for one compile

# label, --backend, --model
MODELS = (("Gemma (local)", "ollama", "gemma4:26b"),
          ("Gemini (Google, paid)", "gemini", "gemini-3.8-flash"))
# label, --memory
MEMORY_CHOICES = (("Memory off", "off"), ("Memory on", "on"), ("Compiled memory", "compiled"))
COMPILED_INDEX = 2
COMPILED_MISSING = "Compiled memory (not compiled yet)"
# label, --require-detail
ZOOM_CHOICES = (("Auto zoom", "auto"), ("Zoom on", "on"), ("Zoom off", "off"))
ZOOM_TIP = ("Zoom: the model names one area and sees it at higher resolution before its final "
            "answer (about twice the calls and time).\nAuto zoom: on for Gemini, off for Gemma.\n"
            "Zoom on with Gemma: the closer look can lower a score but not raise it.")
NO_PRESET = "(none)"
NEW_PRESET = "New preset…"

NO_PHOTOS = "No photos in this folder"
OLLAMA_DOWN = "Ollama is not running. Start it and try again."
OLLAMA_NO_MODEL = "Ollama has no model {model}"
GPU_BUSY = "The GPU is busy: {line}. Try again when it is free."
NO_KEY = "No key found in the key file"
RATE_LIMITED = "Stopped: Gemini rate limit. Try again later."
CLOSE_RUN = "A rating run is going. Stop it and close?"
CLOSE_COMPILE = "Memory is being compiled. Stop it and close?"
CRASHED = "the rating process ended unexpectedly"
PRESET_NOTES = ("Changing a preset's text changes it for every folder that uses it.\n"
                "Photos the model has already rated are rated again on the next run, because "
                "the preset text is part of what is sent.")

_IMPORTED = re.compile(r"^imported (?P<n>\d+) frames \(")
# The stem is the text before the first colon (file names hold none on Windows), so a reason
# that looks like another photo's line cannot move the match.
_PHOTO_OK = re.compile(r"^(?P<stem>[^:]+): (?P<score>\d+) = (?P<stars>[0-5]) stars \(\d+ calls\)")
_PHOTO_FAILED = re.compile(r"^(?P<stem>[^:]+): FAILED\b")
_PHOTO_REFUSED = re.compile(r"^(?P<stem>[^:]+): refused: not a photograph "
                            r"\(score \d+, \d+ calls\)")
WARNING_TEXTS = tuple(text for _field, _value, text in WARNINGS)  # as the command prints them
# Any other "STEM: ..." line after the import line is one finished photo of a kind this
# window does not know (a later result status); it is shown as printed, never as an error.
_PHOTO_OTHER = re.compile(r"^(?P<stem>[^:]+): \S")
_RATE_LIMIT_LINE = "stopped: "  # the command line's rate-limit line, not a photo
_SUMMARY = re.compile(r"^run \S+: (?P<done>\d+) assessed"
                      r"(?: \((?:(?P<refused>\d+) refused: not a photograph|[^)]*)\))?, "
                      r"(?P<cached>\d+) already done, "
                      r"(?P<failed>\d+) failed, (?P<kept>\d+) rated by you \(kept\)")
_NEW_VERSION = re.compile(r"^version #(?P<id>\d+) active for ")
_QUOTED = re.compile(r"'(?:[^'\\]|\\.)*'")  # a Python repr of a string, as the command prints
_ARGPARSE_PREFIX = re.compile(r"^python -m photocull\.\w+(?: \w+)?: error: ")


# ---- command lines ----

def child_command(module: str) -> list[str]:
    """The program and its first arguments for `python -m MODULE`, unbuffered."""
    return [sys.executable, "-u", "-m", module]


def gemini_key_file() -> str | None:
    """The key file named by the environment (never read here)."""
    return os.environ.get(KEY_FILE_ENV, "").strip() or None


def pipeline_args(folder, data_dir, backend: str, model: str, memory: str, zoom: str,
                  key_file: str | None = None) -> list[str]:
    """The arguments after `python -m photocull.pipeline` for a run of the folder."""
    args = [str(folder), "--data", str(data_dir), "--backend", backend, "--model", model,
            "--memory", memory, "--require-detail", zoom]
    if backend == "gemini" and key_file:
        args += ["--key-file", str(key_file)]
    return args


def compile_args(data_dir, scope: str, name, backend: str, model: str,
                 key_file: str | None = None) -> list[str]:
    """The arguments after `python -m photocull.memory` to compile one scope: scope "project"
    with the folder as name, or "preset" with the preset's name."""
    args = ["--data", str(data_dir), "compile"]
    args += [str(name)] if scope == "project" else ["--preset", str(name)]
    args += ["--backend", backend, "--model", model]
    if backend == "gemini" and key_file:
        args += ["--key-file", str(key_file)]
    return args


def redact(text: str, path: str | None) -> str:
    """text with every spelling of the key file's path (and its file name) taken out."""
    if not path:
        return text
    p = Path(path)
    forms = {path, str(p), p.as_posix()}
    try:
        resolved = p.resolve()
        forms |= {str(resolved), resolved.as_posix()}
    except OSError:
        pass
    forms |= {f.replace("\\", "\\\\") for f in forms}  # as Python writes it inside quotes
    for form in sorted(forms, key=len, reverse=True):
        if form:
            text = re.sub(re.escape(form), "the key file", text, flags=re.IGNORECASE)
    if len(p.name) >= 3:
        text = re.sub(re.escape(p.name), "the key file", text, flags=re.IGNORECASE)
    return text


def error_line(lines: list[str], key_file: str | None) -> str:
    """The last line a failed command wrote, readable and without the key file's path."""
    last = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
    if "no key found in" in last.lower():
        return NO_KEY
    return redact(_ARGPARSE_PREFIX.sub("", last), key_file)


# ---- Ollama and the GPU claim ----

def fetch_tags(timeout: float = OLLAMA_TIMEOUT) -> dict:
    """Ollama's list of installed models (raises when Ollama does not answer)."""
    with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def ollama_problem(model: str) -> str | None:
    """Why a Gemma run cannot start now, or None."""
    try:
        data = fetch_tags()
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return OLLAMA_DOWN
    names = set()
    for entry in (data.get("models") or []) if isinstance(data, dict) else []:
        if isinstance(entry, dict):
            names |= {entry.get("name"), entry.get("model")}
    wanted = {model} | (set() if ":" in model else {f"{model}:latest"})
    return None if names & wanted else OLLAMA_NO_MODEL.format(model=model)


def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class GpuClaim:
    """The claim file named by PHOTOCULL_GEMMA_LOCK: one Gemma batch at a time."""

    def __init__(self, path):
        self.path = Path(path)
        self.line: str | None = None  # our line while we hold the claim

    @classmethod
    def from_env(cls) -> GpuClaim | None:
        value = os.environ.get(GPU_CLAIM_ENV, "").strip()
        return cls(value) if value else None

    def holder(self) -> str | None:
        """The line of whoever holds the claim, or None when it is free."""
        try:
            return self.path.read_text(encoding="utf-8").strip() or "no details given"
        except FileNotFoundError:
            return None
        except OSError as exc:
            return f"claim file unreadable ({type(exc).__name__})"

    def take(self, what: str, minutes: int) -> str | None:
        """Create the claim; None when taken by us, else the holder's line."""
        line = f"app window | {what} | est {minutes} min | start {_stamp()}"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "x", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except FileExistsError:
            return self.holder() or "no details given"
        self.line = line
        return None

    def release(self) -> None:
        """Delete our claim (only if it is still ours) and log its end. Safe to call twice."""
        if self.line is None:
            return
        line, self.line = self.line, None
        try:
            if self.path.read_text(encoding="utf-8").strip() == line:
                self.path.unlink()
        except OSError:
            pass
        try:
            with open(self.path.parent / GPU_LOG_NAME, "a", encoding="utf-8") as fh:
                fh.write(f"{line} | end {_stamp()}\n")
        except OSError:
            pass


# ---- small dialogs (module functions, so they can be replaced in tests) ----

def run_dialog(dialog: QDialog) -> bool:
    return dialog.exec() == QDialog.DialogCode.Accepted


def ask(parent, title: str, text: str) -> bool:
    answer = QMessageBox.question(parent, title, text)
    return answer == QMessageBox.StandardButton.Yes


def _local_time(stamp: str) -> str:
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(stamp)


def _dim(label: QLabel) -> None:
    """The theme's dim text colour, set on the label itself so it holds under any style."""
    label.setObjectName("historyDim")
    label.setStyleSheet(f"color: {theme.TEXT_DIM};")


def _combo_width(combo, text: str) -> int:
    """The width a combo box needs to show `text` in full, frame and arrow included."""
    combo.ensurePolished()
    option = QStyleOptionComboBox()
    combo.initStyleOption(option)
    metrics = combo.fontMetrics()
    return combo.style().sizeFromContents(
        QStyle.ContentsType.CT_ComboBox, option,
        QSize(metrics.horizontalAdvance(text), metrics.height()), combo).width()


def _button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep the number keys for rating
    button.setAutoDefault(False)
    return button


class PresetDialog(QDialog):
    """New preset (name and text) or Edit (text of an existing preset)."""

    def __init__(self, parent, store, name: str | None = None):
        super().__init__(parent)
        self.store = store
        self.editing = name is not None
        self.setWindowTitle("Edit preset" if self.editing else "New preset")
        self.resize(480, 300)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Name"))
        self.name_field = QLineEdit(name or "")
        self.name_field.setReadOnly(self.editing)
        layout.addWidget(self.name_field)
        layout.addWidget(QLabel("Text sent with each photo"))
        self.text_field = QPlainTextEdit((store.preset_text(name) or "") if self.editing else "")
        layout.addWidget(self.text_field, 1)
        notes = QLabel(PRESET_NOTES)
        notes.setObjectName("historyDim")
        notes.setWordWrap(True)
        layout.addWidget(notes)
        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.save_button = QPushButton("Save")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.save)
        row.addWidget(self.cancel_button)
        row.addWidget(self.save_button)
        layout.addLayout(row)
        self.name_field.textChanged.connect(self._update)
        self.text_field.textChanged.connect(self._update)
        self._update()

    def name(self) -> str:
        return self.name_field.text().strip()

    def text(self) -> str:
        return self.text_field.toPlainText().strip()

    def _update(self):
        self.save_button.setEnabled(bool(self.name() and self.text()))

    def save(self):
        if not (self.name() and self.text()):
            return
        if (not self.editing and self.store.preset_text(self.name()) is not None
                and not ask(self, "Replace preset",
                            f"A preset named {self.name()} exists. Replace its text?")):
            return
        self.accept()


class MemoryView(QDialog):
    """Read-only view of the open folder's memory, with Compile now."""

    def __init__(self, panel: RunPanel):
        super().__init__(panel.window)
        self.panel = panel
        self.setWindowTitle("Memory")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.resize(620, 640)
        layout = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll, 1)
        self.status = QLabel("")
        _dim(self.status)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        from photocull.ui.main_window import PopupComboBox  # main_window imports this module
        self.target = PopupComboBox()
        self.target.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.target)
        self.compile_button = _button("Compile now")
        self.compile_button.clicked.connect(self._compile)
        row.addWidget(self.compile_button)
        row.addStretch(1)
        self.close_button = _button("Close")
        self.close_button.clicked.connect(self.reject)
        row.addWidget(self.close_button)
        layout.addLayout(row)
        self.sections: dict[str, list[str]] = {}
        self.reload()

    def _add(self, layout, text: str, dim: bool = False) -> None:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if dim:
            _dim(label)
        layout.addWidget(label)

    def reload(self) -> None:
        """Read everything shown again from the store."""
        window = self.panel.window
        store, folder = window.store, window.folder
        key = folder_key(folder)
        preset = store.folder_preset(key)
        preset_text = store.preset_text(preset) if preset else None
        if preset and preset_text is None:
            preset = None
        rules = active_rules(store, key, preset)
        sections: dict[str, list[str]] = {}
        sections["Preset"] = [f"{preset}: {preset_text}"] if preset else ["No preset"]
        sections["This folder's rules"] = [
            f"{_local_time(r['created_at'])[:10]}  {r['text']}"
            for r in rules if r["scope"] == "project"] or ["No rules yet"]
        if preset:
            sections[f"Preset rules: {preset}"] = [
                f"{_local_time(r['created_at'])[:10]}  {r['text']}"
                for r in rules if r["scope"] == "preset"] or ["No rules yet"]
        compiled = []
        for title, scope, scope_key in (("This folder", "project", key),
                                        (f"Preset {preset}", "preset", preset)):
            if scope == "preset" and not preset:
                continue
            v = hk.active_version(store, scope, scope_key)
            if v is None:
                compiled += [f"{title}: Not compiled yet"]
            else:
                compiled += [(f"{title}: version #{v['id']} · "
                              f"{_local_time(v['created_at'])} · {v['model']}"),
                             v["rendered"] or "(empty: nothing is sent)"]
        sections["Compiled memory"] = compiled
        self.sections = sections
        self.rule_texts = {"project": [r["text"] for r in rules if r["scope"] == "project"],
                           "preset": [r["text"] for r in rules if r["scope"] == "preset"]}

        content = QWidget()
        content.setObjectName("memoryContent")
        layout = QVBoxLayout(content)
        for heading, lines in sections.items():
            self._add(layout, heading)
            for line in lines:
                self._add(layout, line, dim=True)
            layout.addSpacing(8)
        layout.addStretch(1)
        self.scroll.setWidget(content)

        current = self.target.currentIndex()
        self.target.clear()
        self.target.addItem("This folder", ("project", str(folder)))
        if preset:
            self.target.addItem(f"Preset: {preset}", ("preset", preset))
        self.target.setCurrentIndex(max(0, min(current, self.target.count() - 1)))
        self.update_controls()

    def texts(self) -> list[str]:
        return [line for heading, lines in self.sections.items() for line in [heading, *lines]]

    def update_controls(self) -> None:
        compiling = self.panel.kind == "compile"
        self.compile_button.setEnabled(not self.panel.busy and not self.panel.checking)
        self.target.setEnabled(not self.panel.busy)
        self.close_button.setEnabled(not compiling and not self.panel.checking)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def _compile(self) -> None:
        scope, name = self.target.currentData()
        self.panel.start_compile(scope, name)

    def reject(self) -> None:  # Close, Esc and the window's close button
        if self.panel.kind == "compile" or self.panel.checking:
            return
        super().reject()


class RunPanel(QObject):
    """The second toolbar row and the child process it starts."""

    _checked = Signal(int, str)  # check number, problem ("" when Ollama is ready)

    def __init__(self, window):
        super().__init__(window)
        from photocull.ui.main_window import PopupComboBox  # main_window imports this module
        self.window = window
        self.process: QProcess | None = None
        self.kind: str | None = None  # "run" or "compile" while a process runs
        self.claim: GpuClaim | None = None
        self.checking = False  # waiting for the Ollama check
        self._check_number = 0
        self._then = None
        self._checked.connect(self._on_checked)
        self.memory_view: MemoryView | None = None
        self.compiled_available = False
        self._reset_run()

        bar = self.toolbar = QToolBar("Rate")
        bar.setObjectName("rateBar")
        bar.setMovable(False)
        bar.addWidget(QLabel("Model"))
        self.model_choice = PopupComboBox()
        for label, backend, model in MODELS:
            self.model_choice.addItem(label, (backend, model))
        bar.addWidget(self.model_choice)
        bar.addWidget(QLabel("Memory"))
        self.memory_choice = PopupComboBox()
        for label, value in MEMORY_CHOICES:
            self.memory_choice.addItem(label, value)
        self.memory_choice.setCurrentIndex(1)  # on, as the command line
        bar.addWidget(self.memory_choice)
        zoom_label = QLabel("Zoom")
        zoom_label.setToolTip(ZOOM_TIP)
        bar.addWidget(zoom_label)
        self.zoom_choice = PopupComboBox()
        for label, value in ZOOM_CHOICES:
            self.zoom_choice.addItem(label, value)
        self.zoom_choice.setCurrentIndex(0)  # auto, as the command line
        self.zoom_choice.setToolTip(ZOOM_TIP)
        bar.addWidget(self.zoom_choice)
        bar.addWidget(QLabel("Preset"))
        self.preset_choice = PopupComboBox()
        bar.addWidget(self.preset_choice)
        for combo in self._combos():
            combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep the number keys for rating
        self.edit_button = _button("Edit…")
        self.edit_button.clicked.connect(self.edit_preset)
        bar.addWidget(self.edit_button)
        self.memory_button = _button("Memory…")
        self.memory_button.clicked.connect(self.show_memory)
        bar.addWidget(self.memory_button)
        bar.addSeparator()
        self.rate_button = _button("Rate folder")
        self.rate_button.clicked.connect(self._rate_clicked)
        bar.addWidget(self.rate_button)
        self.model_choice.currentIndexChanged.connect(lambda _i: self.refresh())
        self.memory_choice.currentIndexChanged.connect(lambda _i: self.refresh())
        self.zoom_choice.currentIndexChanged.connect(lambda _i: self.refresh())
        self.preset_choice.activated.connect(self._preset_chosen)
        self.refresh()

    # ---- state ----

    def _reset_run(self) -> None:
        self.total = 0
        self.rated_lines = 0
        self.imported = False
        self.summary: dict | None = None
        self.stopping = False
        self._out: list[str] = []
        self._err: list[str] = []
        self._out_buffer = b""
        self._err_buffer = b""
        self._key_file: str | None = None

    @property
    def busy(self) -> bool:
        return self.process is not None

    def _frames(self) -> int:
        return len(self.window.model.frames)

    def _status(self, text: str) -> None:
        self.window.statusBar().showMessage(text)

    def _combos(self) -> tuple:
        return self.model_choice, self.memory_choice, self.zoom_choice, self.preset_choice

    def _choice(self) -> tuple[str, str, str]:
        backend, model = self.model_choice.currentData()
        return backend, model, self.memory_choice.currentData()

    def refresh(self) -> None:
        """Enable each control for the current state."""
        has_folder = self.window.folder is not None and self.window.store is not None
        idle = not self.busy and not self.checking
        for combo in self._combos():
            combo.setEnabled(has_folder and idle)
        self.edit_button.setEnabled(has_folder and idle and self.preset_choice.currentIndex() > 0
                                    and self.preset_choice.currentText() != NEW_PRESET)
        self.memory_button.setEnabled(has_folder)
        compiled_blocked = (self.memory_choice.currentIndex() == COMPILED_INDEX
                            and not self.compiled_available)
        if self.kind == "run":
            self.rate_button.setText("Stop")
            self.rate_button.setEnabled(not self.stopping)
        else:
            self.rate_button.setText("Rate folder")
            self.rate_button.setEnabled(has_folder and idle and self._frames() > 0
                                        and not compiled_blocked)
        self.window.open_action.setEnabled(idle)
        self.window._update_apply()
        if self.memory_view is not None:
            self.memory_view.update_controls()

    def update_compiled(self) -> None:
        """The "Compiled memory" entry can be chosen only when the folder or its preset has
        an active compiled version (the check the command line makes)."""
        window = self.window
        self.compiled_available = bool(window.folder is not None and window.store is not None
                                       and hk.has_compiled(window.store, window.folder))
        item = self.memory_choice.model().item(COMPILED_INDEX)
        item.setEnabled(self.compiled_available)
        item.setText(MEMORY_CHOICES[COMPILED_INDEX][0] if self.compiled_available
                     else COMPILED_MISSING)
        self._fit_memory_width()
        self.refresh()

    def _fit_memory_width(self) -> None:
        """The box is as wide as its longest choice needs; the list opens wide enough for the
        greyed entry's reason too."""
        combo = self.memory_choice
        combo.setMaximumWidth(max(_combo_width(combo, label) for label, _ in MEMORY_CHOICES))
        combo.view().setMinimumWidth(max(_combo_width(combo, combo.itemText(i))
                                         for i in range(combo.count())))

    def folder_opened(self) -> None:
        """A folder was opened: show its preset; model, memory and zoom choice stay."""
        self.fill_presets()
        self.update_compiled()
        if self.memory_view is not None:
            self.memory_view.reject()
        if self._frames() == 0:
            self._status(NO_PHOTOS)

    # ---- presets ----

    def fill_presets(self) -> None:
        window = self.window
        combo = self.preset_choice
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(NO_PRESET)
        current = None
        if window.folder is not None and window.store is not None:
            names = window.store.preset_names()
            current = window.store.folder_preset(folder_key(window.folder))
            for name in names:
                combo.addItem(name)
            combo.addItem(NEW_PRESET)
            if current in names:
                combo.setCurrentIndex(names.index(current) + 1)
        combo.blockSignals(False)
        self.refresh()

    def _preset_chosen(self, index: int) -> None:
        window = self.window
        if window.folder is None or window.store is None:
            return
        key = folder_key(window.folder)
        if self.preset_choice.itemText(index) == NEW_PRESET and index == self.preset_choice.count() - 1:
            dialog = PresetDialog(window, window.store)
            if run_dialog(dialog):
                window.store.set_preset(dialog.name(), dialog.text())
                window.store.use_preset(key, dialog.name())
                self._status(f"Preset {dialog.name()} saved and used for this folder")
        elif index == 0:
            window.store.use_preset(key, None)
            self._status("This folder has no preset now")
        else:
            name = self.preset_choice.itemText(index)
            window.store.use_preset(key, name)
            self._status(f"This folder uses preset {name}")
        self.fill_presets()
        self.update_compiled()
        if self.memory_view is not None:
            self.memory_view.reload()

    def edit_preset(self) -> None:
        window = self.window
        name = self.preset_choice.currentText()
        if window.store is None or self.preset_choice.currentIndex() <= 0 or name == NEW_PRESET:
            return
        dialog = PresetDialog(window, window.store, name)
        if run_dialog(dialog) and dialog.text() != (window.store.preset_text(name) or ""):
            window.store.set_preset(name, dialog.text())
            self._status(f"Preset {name} saved")
            if self.memory_view is not None:
                self.memory_view.reload()

    # ---- memory view ----

    def show_memory(self) -> None:
        if self.window.folder is None or self.window.store is None:
            return
        if self.memory_view is None:
            self.memory_view = MemoryView(self)
            self.memory_view.finished.connect(self._memory_view_closed)
        else:
            self.memory_view.reload()
        self.memory_view.open()

    def _memory_view_closed(self, _result) -> None:
        view, self.memory_view = self.memory_view, None
        if view is not None:
            view.deleteLater()

    # ---- starting ----

    def _rate_clicked(self) -> None:
        if self.kind == "run":
            self.stop()
        else:
            self.start_run()

    def start_run(self) -> None:
        window = self.window
        if self.busy or self.checking or window.folder is None or self._frames() == 0:
            return
        backend, model, memory = self._choice()
        if memory == "compiled" and not self.compiled_available:
            return
        if backend == "ollama":
            self._check_gemma(model, self._status, self._launch_run)
        else:
            self._launch_run()

    def start_compile(self, scope: str, name) -> None:
        view = self.memory_view
        if self.busy or self.checking or view is None:
            return
        backend, model, _memory = self._choice()

        def report(text: str) -> None:
            if self.memory_view is view:  # not to a dialog closed during the check
                view.set_status(text)

        def launch():
            if self.memory_view is not view:  # the dialog was closed during the check
                return
            self._launch("compile", "photocull.memory",
                         compile_args(self.window.store.data_dir, scope, name, backend, model,
                                      gemini_key_file()),
                         backend,
                         "compile memory for "
                         + ("this folder" if scope == "project" else f"preset {name}"),
                         COMPILE_MINUTES, report)

        if backend == "ollama":
            self._check_gemma(model, report, launch)
        else:
            launch()

    def _check_gemma(self, model: str, report, then) -> None:
        """GPU claim held by someone else (cheap, first), then Ollama, off the UI thread."""
        claim = GpuClaim.from_env()
        holder = claim.holder() if claim else None
        if holder:
            report(GPU_BUSY.format(line=holder))
            return
        self._check_number += 1
        number = self._check_number
        self.checking = True
        self._then = (report, then)
        report("Checking Ollama…")
        self.refresh()
        threading.Thread(target=lambda: self._checked.emit(number, ollama_problem(model) or ""),
                         daemon=True).start()

    def _on_checked(self, number: int, problem: str) -> None:
        if number != self._check_number or not self.checking:
            return
        self.checking = False
        report, then = self._then
        self._then = None
        self.refresh()
        if problem:
            report(problem)
        else:
            then()

    def _launch_run(self) -> None:
        window = self.window
        backend, model, memory = self._choice()
        total = self._frames()
        ok = self._launch(
            "run", "photocull.pipeline",
            pipeline_args(window.folder, window.store.data_dir, backend, model, memory,
                          self.zoom_choice.currentData(), gemini_key_file()),
            backend, f"rate folder {window.folder.name}, {total} photos",
            max(1, math.ceil(total * SECONDS_PER_PHOTO / 60)), self._status)
        if ok:
            self.total = total
            self._status(f"Preparing {total} photos…")

    def _launch(self, kind: str, module: str, args: list[str], backend: str, what: str,
                minutes: int, report) -> bool:
        claim = None
        if backend == "ollama":
            claim = GpuClaim.from_env()
            if claim is not None:
                holder = claim.take(what, minutes)
                if holder is not None:
                    report(GPU_BUSY.format(line=holder))
                    return False
        self._reset_run()
        self._key_file = gemini_key_file()
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")  # reasons may hold any character
        process.setProcessEnvironment(env)
        command = child_command(module)
        process.setProgram(command[0])
        process.setArguments(command[1:] + args)
        process.readyReadStandardOutput.connect(self._read_out)
        process.readyReadStandardError.connect(self._read_err)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._error)
        self.process, self.kind, self.claim = process, kind, claim
        if kind == "compile":
            report("Compiling…")
        process.start()
        self.refresh()
        return True

    def stop(self, wait: bool = False) -> None:
        """Stop the process; it ends on its own once killed (rated photos stay stored)."""
        process = self.process
        if process is None:
            return
        self.stopping = True
        self.refresh()
        process.kill()
        if wait:
            process.waitForFinished(5000)
            if self.process is process:  # the finished signal did not come
                self._end(process, None, None)

    def confirm_close(self) -> bool:
        """Closing the window: asks while a process runs; on yes stops it first."""
        if not self.busy:
            return True
        text = CLOSE_RUN if self.kind == "run" else CLOSE_COMPILE
        if not ask(self.window, "Close", text):
            return False
        self.stop(wait=True)
        if self.claim is not None:
            self.claim.release()
        return True

    # ---- the child's output ----

    @staticmethod
    def _lines(buffer: bytes, data: bytes) -> tuple[list[str], bytes]:
        buffer += data
        *done, rest = buffer.split(b"\n")
        return [ln.decode("utf-8", "replace").rstrip("\r") for ln in done], rest

    def _read_out(self) -> None:
        process = self.process
        if process is None:
            return
        lines, self._out_buffer = self._lines(self._out_buffer,
                                              bytes(process.readAllStandardOutput()))
        for line in lines:
            self._out_line(line)

    def _read_err(self) -> None:
        process = self.process
        if process is None:
            return
        lines, self._err_buffer = self._lines(self._err_buffer,
                                              bytes(process.readAllStandardError()))
        self._err += lines
        del self._err[:-50]

    def _out_line(self, line: str) -> None:
        self._out.append(line)
        del self._out[:-200]
        if self.kind != "run":
            return
        if m := _IMPORTED.match(line):
            self.imported = True
            self.total = int(m["n"])
            if not self.stopping:
                self._status(f"Rating 0 of {self.total}")
        elif m := _SUMMARY.match(line):
            self.summary = {k: int(v or 0) for k, v in m.groupdict().items()}
        elif not self.imported or line.startswith(_RATE_LIMIT_LINE):
            return
        elif (m := _PHOTO_OK.match(line)) or (m := _PHOTO_FAILED.match(line)) \
                or (m := _PHOTO_REFUSED.match(line)) or (m := _PHOTO_OTHER.match(line)):
            self.rated_lines += 1
            stem = m["stem"]
            if "stars" in m.groupdict():
                shown = f"{stem}: {m['stars']} star{'' if m['stars'] == '1' else 's'}"
                warnings = [w for w in line.split(" · ")[1:] if w in WARNING_TEXTS]
                shown = " · ".join([shown, *warnings])
            elif m.re is _PHOTO_REFUSED:
                shown = f"{stem}: not a photograph"
            elif m.re is _PHOTO_FAILED:
                shown = f"{stem}: failed"
            else:
                shown = redact(line, self._key_file)  # a result kind this window does not know
            self.window.refresh_answers([stem])
            if not self.stopping:
                self._status(f"Rating {self.rated_lines} of {self.total} · {shown}")

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self.process is not None:
            self._end(self.process, None, None, failed_to_start=True)

    def _finished(self, code: int, status) -> None:
        if self.process is not None:
            self._end(self.process, code, status)

    def _end(self, process: QProcess, code, status, failed_to_start: bool = False) -> None:
        if process is not self.process:
            return
        try:
            out = bytes(process.readAllStandardOutput())
            err = bytes(process.readAllStandardError())
        except RuntimeError:
            out = err = b""
        lines, self._out_buffer = self._lines(self._out_buffer, out + b"\n")
        for line in lines:
            if line:
                self._out_line(line)
        lines, self._err_buffer = self._lines(self._err_buffer, err + b"\n")
        self._err += [ln for ln in lines if ln]
        kind = self.kind
        self.process, self.kind = None, None
        if self.claim is not None:
            self.claim.release()
            self.claim = None
        crashed = failed_to_start or status == QProcess.ExitStatus.CrashExit
        if kind == "run":
            self._status(self._run_end_text(code, crashed, failed_to_start))
            self.window.refresh_answers([f.stem for f in self.window.model.frames])
        elif kind == "compile":
            self._compile_ended(code, crashed, failed_to_start)
        process.deleteLater()
        self.refresh()

    def _run_end_text(self, code, crashed: bool, failed_to_start: bool) -> str:
        if self.stopping:
            return (f"Stopped after {self.rated_lines} of {self.total}. Rated photos are kept; "
                    f"Rate folder continues.")
        if failed_to_start:
            return "Could not start the rating process"
        if not crashed and code == 3:
            return RATE_LIMITED
        if not crashed and code == 2:
            return "Not started: " + (error_line(self._err, self._key_file) or "refused")
        s = self.summary
        if crashed or code not in (0, 1) or s is None:
            line = error_line(self._err, self._key_file)
            return line if line == NO_KEY else (
                "Stopped with an error: "
                + (line or (CRASHED if crashed else f"exit code {code}")))
        if s["done"] == 0 and s["failed"] == 0:
            return (f"Nothing to do: all {s['cached'] + s['kept']} photos already have this "
                    f"model's answer")
        extra = ""
        if s["cached"]:
            extra += f", {s['cached']} already done"
        if s["kept"]:
            extra += f", {s['kept']} rated by you (kept)"
        refused = f", {s['refused']} not a photograph" if s["refused"] else ""
        text = f"Done: {s['done'] - s['refused']} rated{refused}, {s['failed']} failed{extra}"
        if s["failed"]:
            text += ". Rate folder tries the failed ones again."
        return text

    def _compile_ended(self, code, crashed: bool, failed_to_start: bool) -> None:
        view = self.memory_view
        out = [ln for ln in self._out if ln.strip()]
        if self.stopping:
            text = "Compile stopped"
        elif failed_to_start:
            text = "Compile failed: could not start the process"
        elif not crashed and code == 0 and out and (m := _NEW_VERSION.match(out[0])):
            text = f"Compiled: version #{m['id']} is active"
        elif not crashed and code == 0 and out:
            text = redact(" ".join(out[:2]), self._key_file)  # already active and empty
        elif (not crashed and code == 1 and self._err
              and self._err[-1].startswith("nothing to compile")):
            text = redact(_unquote(self._err[-1]), self._key_file)
        else:
            line = error_line(self._err or out, self._key_file) or f"exit code {code}"
            rest = re.sub(r"^compile failed\b:?\s*", "", line)
            text = ("Compile failed " + rest if rest.startswith("(")
                    else "Compile failed: " + (rest or line))
        self.update_compiled()
        if view is not None:
            view.reload()
            view.set_status(text)
        self._status(text)


def _unquote(line: str) -> str:
    """Show a string the command printed as a Python repr (a folder path with doubled
    backslashes, in quotes) as the plain text it stands for."""
    def plain(m: re.Match) -> str:
        try:
            return ast.literal_eval(m[0])
        except (ValueError, SyntaxError):
            return m[0]
    return _QUOTED.sub(plain, line)
