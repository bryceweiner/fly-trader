"""Dark Qt stylesheet matching fly-trader.app colors, fonts, and flat 0px corners."""
from __future__ import annotations

BG = "#0b0a10"
SURFACE = "#131119"
SURFACE_2 = "#1b1825"
SURFACE_3 = "#241f33"
BORDER = "#2b2540"
BORDER_STRONG = "#4a3f6b"
TEXT = "#f3effa"
TEXT_MUTED = "#a39ab8"
PINK = "#ff2fb9"
VIOLET = "#8b5cf6"
LIME = "#b6ff3b"
RED = "#ff4d6d"
AMBER = "#ffb020"
GRAY = "#6e6583"

STATUS_COLORS = {
    "green": LIME,
    "amber": AMBER,
    "red": RED,
    "gray": GRAY,
}

QSS = f"""
* {{
    font-family: "Inter", "SF Pro Text", "Segoe UI", system-ui, sans-serif;
    font-size: 13px;
    color: {TEXT};
    border-radius: 0px;
}}

QMainWindow, QDialog, QWizard, QWidget {{
    background-color: {BG};
    color: {TEXT};
}}

QTabWidget::pane {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    top: -1px;
}}

QTabBar::tab {{
    background-color: {SURFACE_2};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    padding: 8px 14px;
    margin-right: 2px;
}}

QTabBar::tab:selected {{
    background-color: {SURFACE};
    color: {TEXT};
    border-top: 2px solid {PINK};
}}

QTabBar::tab:hover:!selected {{
    background-color: {SURFACE_3};
    color: {TEXT};
}}

QGroupBox {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    margin-top: 12px;
    padding: 12px;
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0px 6px;
    color: {VIOLET};
    font-size: 11px;
    text-transform: uppercase;
}}

QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {SURFACE_2};
    border: 1px solid {BORDER};
    padding: 6px 8px;
    selection-background-color: {VIOLET};
    selection-color: {TEXT};
}}

QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus {{
    border: 1px solid {PINK};
}}

QLineEdit[readOnly="true"] {{
    background-color: {SURFACE};
    color: {TEXT_MUTED};
}}

QPlainTextEdit#mono, QTextEdit#mono, QLineEdit#mono, QLabel#mono {{
    font-family: "JetBrains Mono", "SFMono-Regular", "Consolas", monospace;
}}

QPushButton {{
    background-color: {SURFACE_2};
    border: 1px solid {BORDER_STRONG};
    color: {TEXT};
    padding: 7px 14px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {SURFACE_3};
    border-color: {VIOLET};
}}

QPushButton:disabled {{
    background-color: {SURFACE};
    border-color: {BORDER};
    color: {GRAY};
}}

QPushButton#primary {{
    background-color: {PINK};
    border: 1px solid {PINK};
    color: {BG};
    font-weight: 700;
}}

QPushButton#primary:hover {{
    background-color: #ff4ec4;
    border-color: #ff4ec4;
}}

QPushButton#danger {{
    background-color: {SURFACE_2};
    border: 1px solid {RED};
    color: {RED};
    font-weight: 600;
}}

QPushButton#danger:hover {{
    background-color: {RED};
    color: {BG};
}}

QPushButton#accent {{
    background-color: {SURFACE_2};
    border: 1px solid {LIME};
    color: {LIME};
    font-weight: 600;
}}

QPushButton#accent:hover {{
    background-color: {LIME};
    color: {BG};
}}

QCheckBox {{
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER_STRONG};
    background-color: {SURFACE_2};
}}

QCheckBox::indicator:checked {{
    background-color: {PINK};
    border-color: {PINK};
}}

QStatusBar {{
    background-color: {SURFACE};
    border-top: 1px solid {BORDER};
    padding: 4px 8px;
    color: {TEXT_MUTED};
}}

QMenu {{
    background-color: {SURFACE};
    border: 1px solid {BORDER_STRONG};
    padding: 4px 0px;
}}

QMenu::item {{
    padding: 6px 20px;
}}

QMenu::item:selected {{
    background-color: {SURFACE_3};
    color: {PINK};
}}

QMenu::separator {{
    height: 1px;
    background-color: {BORDER};
    margin: 4px 8px;
}}

QTableWidget {{
    background-color: {SURFACE_2};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
}}

QHeaderView::section {{
    background-color: {SURFACE_3};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    padding: 5px 8px;
    font-weight: 600;
}}

QScrollBar:vertical {{
    background-color: {SURFACE};
    width: 10px;
}}

QScrollBar::handle:vertical {{
    background-color: {BORDER_STRONG};
    min-height: 24px;
}}

QScrollBar:horizontal {{
    background-color: {SURFACE};
    height: 10px;
}}

QScrollBar::handle:horizontal {{
    background-color: {BORDER_STRONG};
    min-width: 24px;
}}
"""
