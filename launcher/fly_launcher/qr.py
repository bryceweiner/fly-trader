"""Pure-Qt sharp QR code widget rendered via QPainter (zero HTML, zero Pillow dependency)."""
from __future__ import annotations

import qrcode
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from . import theme


class QrWidget(QWidget):
    """Displays a deposit address as a crisp, sharp-cornered QR code with a quiet zone."""

    def __init__(self, data: str = "", size: int = 168, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = size
        self._matrix: list[list[bool]] = []
        self.setFixedSize(size, size)
        self.set_data(data)

    def sizeHint(self) -> QSize:
        return QSize(self._size, self._size)

    def set_data(self, data: str) -> None:
        text = (data or "").strip()
        if not text:
            self._matrix = []
            self.update()
            return
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=1,
            border=2,
        )
        qr.add_data(text)
        qr.make(fit=True)
        self._matrix = qr.get_matrix()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if not self._matrix:
            painter.fillRect(self.rect(), QColor(theme.SURFACE_2))
            painter.setPen(QColor(theme.BORDER))
            painter.drawRect(0, 0, self.width() - 1, self.height() - 1)
            painter.setPen(QColor(theme.TEXT_MUTED))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No wallet\naddress")
            return
        painter.fillRect(self.rect(), QColor("#ffffff"))
        n = len(self._matrix)
        cell = min(self.width(), self.height()) / n
        off_x = (self.width() - cell * n) / 2.0
        off_y = (self.height() - cell * n) / 2.0
        painter.setBrush(QColor("#0b0a10"))
        painter.setPen(Qt.PenStyle.NoPen)
        for r, row in enumerate(self._matrix):
            for c, val in enumerate(row):
                if val:
                    painter.drawRect(QRectF(off_x + c * cell, off_y + r * cell, cell + 0.25, cell + 0.25))
