"""Look & feel: dark / light themes and the small widgets used by the studio window."""
import base64
import numpy as np
from PySide6 import QtWidgets, QtGui, QtCore

import logo_data

THEMES = {
    "dark": dict(bg="#121214", panel="#1b1b1e", panel2="#252529", line="#2d2d33", text="#ececef", mute="#8e8e97",
                 acc="#f7d633", acc_t="#17171a", hover="#2f2f35", sel="#3a3a42", view="#0d0d0f", knob="#e9e9ee"),
    "light": dict(bg="#eceef2", panel="#ffffff", panel2="#f2f3f6", line="#dadce3", text="#1c1c20", mute="#6f7280",
                  acc="#f5c400", acc_t="#17171a", hover="#e4e6ec", sel="#d5d8e1", view="#dfe1e7", knob="#2a2a30"),
}


def qss(name):
    c = THEMES[name]
    return """
* { font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif; font-size: 12px; }
QWidget { background: %(bg)s; color: %(text)s; }
QMainWindow, QDialog { background: %(bg)s; }
QLabel { background: transparent; }
QLabel#mute { color: %(mute)s; }
QLabel#title { font-size: 13px; font-weight: 600; }
QFrame#panel, QWidget#panel { background: %(panel)s; border: 1px solid %(line)s; border-radius: 10px; }
QWidget#flat { background: transparent; }
QMenuBar { background: %(bg)s; color: %(text)s; border-bottom: 1px solid %(line)s; }
QMenuBar::item { padding: 5px 10px; background: transparent; }
QMenuBar::item:selected { background: %(hover)s; border-radius: 4px; }
QMenu { background: %(panel)s; border: 1px solid %(line)s; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 14px; border-radius: 4px; }
QMenu::item:selected { background: %(hover)s; }
QMenu::separator { height: 1px; background: %(line)s; margin: 4px 6px; }
QPushButton { background: %(panel2)s; border: 1px solid %(line)s; border-radius: 7px; padding: 6px 12px; }
QPushButton:hover { background: %(hover)s; }
QPushButton:pressed { background: %(sel)s; }
QPushButton:disabled { color: %(mute)s; }
QPushButton#accent { background: %(acc)s; color: %(acc_t)s; border: none; font-weight: 600; }
QPushButton#accent:hover { background: %(acc)s; }
QPushButton#ghost { background: transparent; border: none; }
QPushButton#ghost:hover { background: %(hover)s; }
QPushButton#tab { background: transparent; border: none; border-radius: 0; padding: 8px 16px; color: %(mute)s; font-size: 14px; }
QPushButton#tab:checked { color: %(text)s; border-bottom: 2px solid %(acc)s; font-weight: 600; }
QPushButton#nav { background: transparent; border: none; text-align: left; padding: 8px 12px; border-radius: 8px; }
QPushButton#nav:hover { background: %(hover)s; }
QPushButton#nav:checked { background: %(sel)s; font-weight: 600; }
QPushButton#strip { background: transparent; border: none; border-radius: 8px; padding: 8px 2px; color: %(mute)s; font-size: 11px; }
QPushButton#strip:hover { background: %(hover)s; color: %(text)s; }
QPushButton#strip:checked { background: %(sel)s; color: %(text)s; font-weight: 600; }
QPushButton#seg { border-radius: 0; padding: 5px 12px; margin: 0; }
QPushButton#seg:checked { background: %(sel)s; font-weight: 600; }
QToolButton#sec { background: transparent; border: none; font-weight: 600; text-align: left; padding: 6px 2px; }
QComboBox { background: %(panel2)s; border: 1px solid %(line)s; border-radius: 7px; padding: 5px 8px; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView { background: %(panel)s; border: 1px solid %(line)s; selection-background-color: %(sel)s; color: %(text)s; }
QLineEdit, QSpinBox { background: %(panel2)s; border: 1px solid %(line)s; border-radius: 7px; padding: 5px 8px; }
QSlider::groove:horizontal { height: 3px; background: %(line)s; border-radius: 1px; }
QSlider::sub-page:horizontal { background: %(mute)s; border-radius: 1px; }
QSlider::handle:horizontal { background: %(knob)s; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; }
QSlider::handle:horizontal:hover { background: %(acc)s; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: %(line)s; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: %(mute)s; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 8px; }
QScrollBar::handle:horizontal { background: %(line)s; border-radius: 4px; min-width: 30px; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { border-radius: 8px; padding: 4px; color: %(mute)s; }
QListWidget::item:hover { background: %(hover)s; }
QListWidget::item:selected { background: %(sel)s; color: %(text)s; }
QTableWidget { background: %(panel)s; gridline-color: %(line)s; border: 1px solid %(line)s; }
QHeaderView::section { background: %(panel2)s; border: none; padding: 5px; }
QProgressBar { background: %(panel2)s; border: none; border-radius: 4px; height: 6px; text-align: center; color: transparent; }
QProgressBar::chunk { background: %(acc)s; border-radius: 4px; }
QToolTip { background: %(panel)s; color: %(text)s; border: 1px solid %(line)s; padding: 4px; }
QStatusBar { background: %(bg)s; color: %(mute)s; }
""" % c


def logo_pixmap(theme, height=26):
    """the white logo recoloured for the theme"""
    raw = base64.b64decode(logo_data.LOGO_PNG_B64)
    img = QtGui.QImage.fromData(raw, "PNG").convertToFormat(QtGui.QImage.Format_ARGB32)
    col = QtGui.QColor("#ffffff" if theme == "dark" else "#2b2b31")
    p = QtGui.QPainter(img)
    p.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    p.fillRect(img.rect(), col)
    p.end()
    # the script logo is very thin: thicken it a little so it reads on screen
    return QtGui.QPixmap.fromImage(img).scaledToHeight(height, QtCore.Qt.SmoothTransformation)


# ------------------------------------------------------------------ widgets
class Toggle(QtWidgets.QAbstractButton):
    """iOS style switch (drop-in for QCheckBox: isChecked / setChecked / toggled)"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFixedSize(36, 20)
        self.theme = "dark"

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        c = THEMES[self.theme]
        on = self.isChecked()
        p.setBrush(QtGui.QColor(c["acc"] if on else c["line"]))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 9, 9)
        p.setBrush(QtGui.QColor("#ffffff" if not on else c["acc_t"]))
        x = self.width() - 18 if on else 3
        p.drawEllipse(QtCore.QRectF(x, 3, 14, 14))


class ResetSlider(QtWidgets.QSlider):
    """double click = back to default"""

    def __init__(self, default):
        super().__init__(QtCore.Qt.Horizontal)
        self.default = default

    def mouseDoubleClickEvent(self, e):
        self.setValue(self.default)

    def wheelEvent(self, e):  # scrolling the panel must not move sliders by accident
        e.ignore()


class SliderRow(QtWidgets.QWidget):
    def __init__(self, label, lo, hi, d, scale=1.0):
        super().__init__()
        self.scale = scale
        self.fmt = (lambda v: ("%.1f" % (v * scale))) if scale != 1 else (lambda v: "%d" % v)
        self.slider = ResetSlider(d)
        self.slider.setRange(lo, hi)
        self.slider.setValue(d)
        self.name = QtWidgets.QLabel(label)
        self.val = QtWidgets.QLabel(self.fmt(d))
        self.val.setObjectName("mute")
        self.val.setAlignment(QtCore.Qt.AlignRight)
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.name, 1)
        top.addWidget(self.val)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 4)
        v.setSpacing(2)
        v.addLayout(top)
        v.addWidget(self.slider)
        self.slider.valueChanged.connect(lambda x: self.val.setText(self.fmt(x)))


class Section(QtWidgets.QWidget):
    """collapsible group of controls"""

    def __init__(self, title, expanded=True):
        super().__init__()
        self.head = QtWidgets.QToolButton()
        self.head.setObjectName("sec")
        self.head.setText(title)
        self.head.setCheckable(True)
        self.head.setChecked(expanded)
        self.head.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.head.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.head.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.body = QtWidgets.QWidget()
        self.body.setObjectName("flat")
        self.vbox = QtWidgets.QVBoxLayout(self.body)
        self.vbox.setContentsMargins(4, 0, 4, 6)
        self.vbox.setSpacing(4)
        self.body.setVisible(expanded)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setObjectName("line")
        line.setStyleSheet("background:transparent;")
        self.head.toggled.connect(self._toggle)

    def _toggle(self, on):
        self.body.setVisible(on)
        self.head.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)

    def add(self, w):
        self.vbox.addWidget(w)


class Histogram(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(74)
        self.data = None
        self.theme = "dark"

    def set_data(self, d):
        self.data = d
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        c = THEMES[self.theme]
        p.setBrush(QtGui.QColor(c["panel2"]))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(self.rect(), 8, 8)
        if self.data is None:
            return
        w, h = self.width() - 12, self.height() - 10
        mx = float(self.data.max()) + 1e-6
        cols = ["#ff5a5a", "#4cd964", "#4a90ff"]
        for k in range(3):
            pts = [QtCore.QPointF(6, 5 + h)]
            n = self.data.shape[1]
            for i in range(n):
                pts.append(QtCore.QPointF(6 + w * i / (n - 1), 5 + h - h * min(1.0, self.data[k, i] / mx * 1.6)))
            pts.append(QtCore.QPointF(6 + w, 5 + h))
            col = QtGui.QColor(cols[k])
            col.setAlpha(95)
            p.setBrush(col)
            p.drawPolygon(QtGui.QPolygonF(pts))


class Viewer(QtWidgets.QWidget):
    """Original | After side by side (or one of them), wheel = zoom, drag = pan, double click = fit"""
    filesDropped = QtCore.Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setMinimumSize(300, 240)
        self.before = None
        self.after = None
        self.mode = "split"
        self.zoom = 1.0
        self.pan = QtCore.QPointF(0, 0)
        self._drag = None
        self.theme = "dark"
        self.busy = False
        self.text = "Drop photos here or click  Create New"

    def set_images(self, before, after):
        if before is not None:
            self.before = before
        if after is not None:
            self.after = after
        self.update()

    def clear(self):
        self.before = self.after = None
        self.update()

    def set_mode(self, m):
        self.mode = m
        self.update()

    def fit(self):
        self.zoom, self.pan = 1.0, QtCore.QPointF(0, 0)
        self.update()

    def _target(self, img, rect):
        s0 = min(rect.width() / img.width(), rect.height() / img.height()) * 0.97
        s = s0 * self.zoom
        w, h = img.width() * s, img.height() * s
        c = rect.center() + self.pan
        return QtCore.QRectF(c.x() - w / 2, c.y() - h / 2, w, h)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        c = THEMES[self.theme]
        p.fillRect(self.rect(), QtGui.QColor(c["view"]))
        if self.after is None and self.before is None:
            p.setPen(QtGui.QColor(c["mute"]))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.text)
            return
        r = QtCore.QRectF(self.rect())
        if self.mode == "split" and self.before is not None and self.after is not None:
            half = (r.width() - 8) / 2
            panes = [(QtCore.QRectF(r.left(), r.top(), half, r.height()), self.before, "Original"),
                     (QtCore.QRectF(r.left() + half + 8, r.top(), half, r.height()), self.after, "After")]
        elif self.mode == "before" and self.before is not None:
            panes = [(r, self.before, "Original")]
        else:
            panes = [(r, self.after or self.before, "After")]
        for rect, img, label in panes:
            p.save()
            p.setClipRect(rect)
            p.drawImage(self._target(img, rect), img)
            p.restore()
            p.setPen(QtGui.QColor(c["mute"]))
            p.drawText(rect.adjusted(10, 6, -10, -6), QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft, label)
        if self.busy:
            p.setBrush(QtGui.QColor(c["acc"]))
            p.setPen(QtCore.Qt.NoPen)
            p.drawEllipse(QtCore.QPointF(r.right() - 16, r.top() + 16), 5, 5)

    def wheelEvent(self, e):
        f = 1.15 ** (e.angleDelta().y() / 120.0)
        nz = max(1.0, min(10.0, self.zoom * f))
        self.pan = self.pan * (nz / self.zoom) if nz > 1 else QtCore.QPointF(0, 0)
        self.zoom = nz
        self.update()

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._drag is not None and self.zoom > 1:
            self.pan += e.position() - self._drag
            self._drag = e.position()
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.filesDropped.emit([u.toLocalFile() for u in e.mimeData().urls()])
