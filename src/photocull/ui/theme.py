"""Visual tokens and the application stylesheet.

One place for colours, radii and spacing, so the look can change without touching the widgets.
Dark gray surfaces, moderate corner rounding and a single blue accent for selection and focus.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

# Surfaces, darkest to lightest
CANVAS = "#1b1b1b"  # behind the large image
WELL = "#232323"  # thumbnail grid
WINDOW = "#2b2b2b"  # window, toolbar, status bar
CONTROL = "#3a3a3a"  # buttons
CONTROL_HOVER = "#464646"
CONTROL_PRESSED = "#303030"
BORDER = "#4a4a4a"
THUMB_EMPTY = "#303030"  # thumbnail not loaded yet
THUMB_FAILED = "#5a2a2a"  # thumbnail could not be read

# Text
TEXT = "#dcdcdc"
TEXT_DIM = "#9c9c9c"
TEXT_ON_ACCENT = "#ffffff"

# The one accent: selection and keyboard focus only
ACCENT = "#1f62d6"
ACCENT_HOVER = "#2a70e8"

# Star ratings: a second cue next to the star count (the count stays the main one, so the
# red-green ramp does not exclude colour-blind users). 5 = green (keep) ... 1 = red.
RATING_COLOURS = {1: "#d9534f", 2: "#e8833a", 3: "#e3c23a", 4: "#9bc53d", 5: "#4caf50"}
STAR_EMPTY = "#5c5c5c"  # unfilled stars in the rating bar
STAR_HOVER = "#b4b4b4"  # stars the pointer would set
SUGGESTION_OPACITY = 0.35  # the model's stars and strip on frames the user has not rated

# The small rule switch on each line of a photo's change history: grays only, so the accent
# stays for selection and focus.
SWITCH_ON = TEXT_DIM
SWITCH_ON_HOVER = STAR_HOVER
SWITCH_OFF = CONTROL_HOVER
SWITCH_OFF_HOVER = STAR_EMPTY

RADIUS = 6  # controls and thumbnail tiles
RADIUS_LARGE = 8  # panels
SPACE = 8

# A plain arrow in the sort box, without the native button frame around it.
ARROW_DOWN = (Path(__file__).with_name("arrow-down.svg")).as_posix()
# Tick boxes (T-19 U9, review X5): a visible outline on the control colour and a light-gray
# check, no accent; disabled has a darker outline and a dim check.
CHECK = (Path(__file__).with_name("check.svg")).as_posix()  # stroke = TEXT
CHECK_DISABLED = (Path(__file__).with_name("check-disabled.svg")).as_posix()  # = STAR_EMPTY
# Caution triangle before "Not a photograph" and the answer warnings (viewer) and next to the
# name of a refused photo (grid); a line drawing in the text grays, no new colour.
WARNING = (Path(__file__).with_name("warning.svg")).as_posix()  # stroke = TEXT
WARNING_DIM = (Path(__file__).with_name("warning-dim.svg")).as_posix()  # stroke = TEXT_DIM

STYLESHEET = f"""
QMainWindow, QDialog, QMessageBox {{ background: {WINDOW}; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QToolTip {{
    background: {CONTROL}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 6px;
}}

QToolBar {{
    background: {WINDOW}; border: none; border-bottom: 1px solid {CANVAS};
    padding: {SPACE // 2}px {SPACE}px; spacing: {SPACE}px;
}}
QToolButton, QPushButton {{
    background: {CONTROL}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: 5px 12px; min-height: 18px;
}}
QToolButton:hover, QPushButton:hover {{ background: {CONTROL_HOVER}; }}
QToolButton:pressed, QPushButton:pressed {{ background: {CONTROL_PRESSED}; }}
QToolButton:focus, QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:default {{ background: {ACCENT}; border-color: {ACCENT}; color: {TEXT_ON_ACCENT}; }}
QPushButton:default:hover {{ background: {ACCENT_HOVER}; }}
QToolButton:disabled, QPushButton:disabled {{ color: {TEXT_DIM}; background: {WINDOW}; }}
QToolButton:checked {{ background: {CONTROL}; }}
QToolBar QLabel {{ color: {TEXT_DIM}; }}
QComboBox {{
    background: {CONTROL}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: 4px 10px; min-height: 18px;
    combobox-popup: 0;  /* a list under the box, not the menu panel over it */
}}
QComboBox:hover {{ background: {CONTROL_HOVER}; }}
QComboBox::drop-down {{ border: none; background: transparent; width: 22px; }}
QComboBox::down-arrow {{ image: url({ARROW_DOWN}); width: 10px; height: 6px; }}
QLineEdit, QPlainTextEdit {{
    background: {WELL}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: 4px 8px; min-height: 18px;
}}
QLineEdit:hover, QPlainTextEdit:hover {{ border-color: {STAR_HOVER}; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QPlainTextEdit:disabled {{ color: {TEXT_DIM}; background: {WINDOW}; }}
QComboBoxPrivateContainer {{ background: transparent; border: none; margin: 0; padding: 0; }}
QListView#comboPopup {{
    background: {CONTROL}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: {SPACE // 2}px; outline: 0;
}}
QListView#comboPopup::item {{
    color: {TEXT}; border: none; border-radius: 4px; padding: 4px 8px; min-height: 18px;
}}
QListView#comboPopup::item:hover {{ background: {CONTROL_HOVER}; }}
QListView#comboPopup::item:selected {{ background: {ACCENT}; color: {TEXT_ON_ACCENT}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox:disabled {{ color: {STAR_EMPTY}; }}
QCheckBox::indicator {{
    width: 12px; height: 12px; border-radius: 3px;
    background: {CONTROL}; border: 1px solid {TEXT_DIM};
}}
QCheckBox::indicator:hover {{ border-color: {STAR_HOVER}; background: {CONTROL_HOVER}; }}
QCheckBox::indicator:checked {{ image: url({CHECK}); }}
QCheckBox::indicator:disabled {{ background: {WINDOW}; border-color: {BORDER}; }}
QCheckBox::indicator:checked:disabled {{ image: url({CHECK_DISABLED}); }}
QWidget#correctionHistory QLabel {{ color: {TEXT_DIM}; }}
QLabel#historyDim {{ color: {TEXT_DIM}; }}

QListView {{
    background: {WELL}; border: 1px solid {CANVAS}; border-radius: {RADIUS_LARGE}px;
    padding: {SPACE // 2}px; outline: 0;
}}
QListView::item {{
    color: {TEXT}; border-radius: {RADIUS}px; padding: 6px 4px 4px 4px;
}}
QListView::item:hover {{ background: {CONTROL}; }}
QListView::item:selected {{ background: {ACCENT}; color: {TEXT_ON_ACCENT}; }}
QListView::item:selected:hover {{ background: {ACCENT_HOVER}; }}

QLabel#imageView {{
    background: {CANVAS}; color: {TEXT_DIM}; border-radius: {RADIUS_LARGE}px;
}}
QLabel#frameInfo {{ color: {TEXT}; padding: 2px 2px; }}

QScrollArea {{ background: transparent; border: none; }}
QWidget#memoryContent {{ background: transparent; }}
QSplitter::handle {{ background: {WINDOW}; }}
QSplitter::handle:horizontal {{ width: {SPACE}px; }}
QSplitter::handle:hover {{ background: {CONTROL}; }}

QStatusBar {{ background: {WINDOW}; color: {TEXT_DIM}; border-top: 1px solid {CANVAS}; }}
QStatusBar QLabel {{ color: {TEXT_DIM}; }}

QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle {{ background: {BORDER}; border-radius: 4px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: #5c5c5c; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def apply_theme(app: QApplication) -> None:
    """Give the whole application the dark look, the same on every platform."""
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # Qt 6.8+: dark title bar and native dialogs
        hints.setColorScheme(Qt.ColorScheme.Dark)
    palette = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, WINDOW),
        (QPalette.ColorRole.Base, WELL),
        (QPalette.ColorRole.AlternateBase, WINDOW),
        (QPalette.ColorRole.Button, CONTROL),
        (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.ButtonText, TEXT),
        (QPalette.ColorRole.ToolTipBase, CONTROL),
        (QPalette.ColorRole.ToolTipText, TEXT),
        (QPalette.ColorRole.PlaceholderText, TEXT_DIM),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, TEXT_ON_ACCENT),
    ):
        palette.setColor(role, QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
