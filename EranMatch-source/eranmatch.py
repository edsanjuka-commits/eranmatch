"""
EranMatch Pro - Windows desktop app (PySide6)
Tabs: Match | Retouch | Adjust | HSL | Curves & Grade | Effects | Crop | Export
Settings can be saved / loaded as presets (.json) and are applied to the whole batch.
"""
import os
import sys
import json
import numpy as np
import cv2
from PySide6 import QtWidgets, QtGui, QtCore

import shutil
import core
import adjust
import exif
import upscale
import cull
import looks

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
ASPECTS = ["Original", "1:1", "4:5", "5:4", "3:2", "2:3", "16:9", "9:16", "3:4", "4:3"]


class ResetSlider(QtWidgets.QSlider):
    """double click = reset to default"""
    def __init__(self, default):
        super().__init__(QtCore.Qt.Horizontal)
        self.default = default

    def mouseDoubleClickEvent(self, e):
        self.setValue(self.default)


def nest(flat):
    out = {}
    for path, v in flat.items():
        d = out
        parts = path.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def qimg(rgb):
    u = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    h, w = u.shape[:2]
    return QtGui.QImage(u.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


class CullDialog(QtWidgets.QDialog):
    """sharpness / exposure / closed eyes / duplicate groups -> keep the best, copy the picks"""

    def __init__(self, parent=None, folder=None):
        super().__init__(parent)
        self.setWindowTitle("Photo culling")
        self.resize(900, 620)
        self.folder, self.items = folder, []
        self.lbl = QtWidgets.QLabel(folder or "Choose a folder")
        b1 = QtWidgets.QPushButton("Choose folder")
        b2 = QtWidgets.QPushButton("Analyze")
        b3 = QtWidgets.QPushButton("Auto pick best of each group")
        b4 = QtWidgets.QPushButton("Copy picks to folder...")
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Keep", "Photo", "Score", "Group", "Problems"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.bar = QtWidgets.QProgressBar()
        row = QtWidgets.QHBoxLayout()
        for b in (b1, b2, b3, b4):
            row.addWidget(b)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.lbl)
        lay.addLayout(row)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.bar)
        b1.clicked.connect(self.choose)
        b2.clicked.connect(self.scan)
        b3.clicked.connect(self.auto)
        b4.clicked.connect(self.copy)

    def choose(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Photos folder")
        if d:
            self.folder = d
            self.lbl.setText(d)

    def scan(self):
        if not self.folder:
            return

        def prog(n, total):
            self.bar.setMaximum(total)
            self.bar.setValue(n)
            QtWidgets.QApplication.processEvents()

        self.items = cull.scan_folder(self.folder, prog)
        self.fill()

    def fill(self):
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(sorted(self.items, key=lambda x: x["name"])):
            k = QtWidgets.QTableWidgetItem()
            k.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            k.setCheckState(QtCore.Qt.Checked if it.get("keep") else QtCore.Qt.Unchecked)
            self.table.setItem(r, 0, k)
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(it["name"]))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(str(it["score"])))
            self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(str(it["group"])))
            self.table.setItem(r, 4, QtWidgets.QTableWidgetItem(", ".join(it["flags"])))

    def auto(self):
        cull.auto_pick(self.items)
        self.fill()

    def picks(self):
        by = {it["name"]: it for it in self.items}
        out = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() == QtCore.Qt.Checked:
                out.append(by[self.table.item(r, 1).text()]["path"])
        return out

    def copy(self):
        picks = self.picks()
        if not picks:
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Copy picks to")
        if d:
            for p in picks:
                shutil.copy2(p, d)
            QtWidgets.QMessageBox.information(self, "Culling", "%d photos copied to %s" % (len(picks), d))


class Main(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EranMatch Pro")
        self.resize(1150, 900)
        self.ctrl = {}
        self.ref_path = None
        self.files = []
        self.out_dir = None
        self._ref = (None, None)
        self._pv = {}
        self.busy = False

        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.do_preview)

        # ---------- top
        self.btn_ref = QtWidgets.QPushButton("Reference image (optional)")
        self.btn_in = QtWidgets.QPushButton("Photos folder")
        self.btn_out = QtWidgets.QPushButton("Output folder")
        top = QtWidgets.QHBoxLayout()
        for b in (self.btn_ref, self.btn_in, self.btn_out):
            top.addWidget(b)
        self.info = QtWidgets.QLabel("")
        self.cmb = QtWidgets.QComboBox()
        self.auto = QtWidgets.QCheckBox("Auto preview")
        self.auto.setChecked(True)
        self.btn_prev = QtWidgets.QPushButton("Preview")
        prow = QtWidgets.QHBoxLayout()
        prow.addWidget(QtWidgets.QLabel("Preview photo:"))
        prow.addWidget(self.cmb, 1)
        prow.addWidget(self.auto)
        prow.addWidget(self.btn_prev)

        self.preview = QtWidgets.QLabel("Photos folder select karanna")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumHeight(360)
        self.preview.setStyleSheet("background:#151515;color:#aaa;")
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self.tabs = QtWidgets.QTabWidget()
        self.build_tabs()

        # ---------- bottom
        self.btn_run = QtWidgets.QPushButton("Process all (batch)")
        self.btn_save = QtWidgets.QPushButton("Save preset")
        self.btn_load = QtWidgets.QPushButton("Load preset")
        self.btn_reset = QtWidgets.QPushButton("Reset all")
        self.btn_lut = QtWidgets.QPushButton("Export .cube LUT")
        self.bar = QtWidgets.QProgressBar()
        bot = QtWidgets.QHBoxLayout()
        self.cmb_look = QtWidgets.QComboBox()
        self.cmb_look.addItems(list(looks.LOOKS))
        self.btn_look = QtWidgets.QPushButton("Apply look")
        self.btn_cull = QtWidgets.QPushButton("Photo culling...")
        for b in (self.btn_run, self.btn_save, self.btn_load, self.btn_reset, self.btn_lut):
            bot.addWidget(b)
        bot2 = QtWidgets.QHBoxLayout()
        bot2.addWidget(QtWidgets.QLabel("Look:"))
        bot2.addWidget(self.cmb_look, 1)
        bot2.addWidget(self.btn_look)
        bot2.addWidget(self.btn_cull)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.info)
        lay.addLayout(prow)
        lay.addWidget(self.preview, 3)
        lay.addWidget(self.tabs, 2)
        lay.addLayout(bot)
        lay.addLayout(bot2)
        lay.addWidget(self.bar)

        self.btn_ref.clicked.connect(self.pick_ref)
        self.btn_in.clicked.connect(self.pick_in)
        self.btn_out.clicked.connect(self.pick_out)
        self.btn_prev.clicked.connect(self.do_preview)
        self.cmb.currentIndexChanged.connect(self.schedule)
        self.btn_run.clicked.connect(self.do_run)
        self.btn_save.clicked.connect(self.save_preset)
        self.btn_load.clicked.connect(self.load_preset)
        self.btn_reset.clicked.connect(self.reset_all)
        self.btn_lut.clicked.connect(self.do_lut)
        self.btn_look.clicked.connect(lambda: self.apply_look(self.cmb_look.currentText()))
        self.btn_cull.clicked.connect(self.open_cull)
        self.status()

    # ------------------------------------------------------------ control builders
    def new_tab(self, name):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(page)
        self.tabs.addTab(sc, name)
        return v

    def group(self, vbox, title):
        gb = QtWidgets.QGroupBox(title)
        f = QtWidgets.QFormLayout(gb)
        vbox.addWidget(gb)
        return f

    def add_slider(self, form, path, label, lo, hi, d, scale=1.0):
        sl = ResetSlider(d)
        sl.setRange(lo, hi)
        sl.setValue(d)
        fmt = (lambda v: ("%.1f" % v) if scale != 1 else ("%d" % v))
        val = QtWidgets.QLabel(fmt(d * scale))
        val.setMinimumWidth(42)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(sl, 1)
        row.addWidget(val)
        w = QtWidgets.QWidget()
        w.setLayout(row)
        sl.valueChanged.connect(lambda v, val=val: (val.setText(fmt(v * scale)), self.schedule()))
        form.addRow(label, w)
        self.ctrl[path] = ("slider", sl, scale, d)

    def add_check(self, form, path, label, d=False):
        c = QtWidgets.QCheckBox(label)
        c.setChecked(d)
        c.toggled.connect(self.schedule)
        form.addRow(c)
        self.ctrl[path] = ("check", c, 1, d)

    def add_combo(self, form, path, label, items, d=None):
        c = QtWidgets.QComboBox()
        c.addItems(items)
        if d:
            c.setCurrentText(d)
        c.currentIndexChanged.connect(self.schedule)
        form.addRow(label, c)
        self.ctrl[path] = ("combo", c, 1, d or items[0])

    def add_color(self, form, path, label, d):
        b = QtWidgets.QPushButton(d)
        b.setStyleSheet("background:%s;color:#fff;padding:4px;" % d)

        def pick():
            col = QtWidgets.QColorDialog.getColor(QtGui.QColor(b.text()), self)
            if col.isValid():
                b.setText(col.name())
                b.setStyleSheet("background:%s;color:#fff;padding:4px;" % col.name())
                self.schedule()

        b.clicked.connect(pick)
        form.addRow(label, b)
        self.ctrl[path] = ("color", b, 1, d)

    def add_file(self, form, path, label):
        b = QtWidgets.QPushButton("(none)")

        def pick():
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, label, "", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
            if p:
                b.setText(p)
                self.schedule()

        b.clicked.connect(pick)
        form.addRow(label, b)
        self.ctrl[path] = ("file", b, 1, "(none)")

    def add_spin(self, form, path, label, lo, hi, d):
        s = QtWidgets.QSpinBox()
        s.setRange(lo, hi)
        s.setValue(d)
        form.addRow(label, s)
        self.ctrl[path] = ("spin", s, 1, d)

    def add_text(self, form, path, label, d):
        t = QtWidgets.QLineEdit(d)
        form.addRow(label, t)
        self.ctrl[path] = ("text", t, 1, d)

    def build_tabs(self):
        # Match
        v = self.new_tab("Match")
        f = self.group(v, "Reference color match")
        self.add_combo(f, "mode", "Apply to (AI auto mask)", ["Both", "Subject", "Background"])
        self.add_slider(f, "match.strength", "Match strength %", 0, 100, 100)
        self.add_slider(f, "match.tone", "Tone match %", 0, 100, 60)
        self.add_slider(f, "match.hue", "Max hue shift °", 2, 45, 20)
        self.add_check(f, "match.skin", "Skin protect", True)
        v.addStretch(1)

        # Retouch
        v = self.new_tab("Retouch")
        f = self.group(v, "Skin retouch")
        self.add_check(f, "rt.on", "Enable skin retouch", False)
        self.add_slider(f, "rt.smooth", "Skin smooth %", 0, 100, 40)
        self.add_slider(f, "rt.texture", "Texture keep %", 0, 100, 70)
        self.add_slider(f, "rt.blemish", "Blemish removal %", 0, 100, 50)
        self.add_slider(f, "rt.pores", "Scar / pore softening %", 0, 100, 50)
        self.add_slider(f, "rt.even", "Tone even %", 0, 100, 40)
        self.add_slider(f, "rt.redness", "Redness reduce %", 0, 100, 30)
        f = self.group(v, "Skin tone")
        self.add_slider(f, "skin.match", "Match skin tone to reference %", 0, 100, 0)
        self.add_slider(f, "skin.body_face", "Body skin follows face tone %", 0, 100, 0)
        self.add_slider(f, "skin.fill", "Face fill light (reduce shadows) %", 0, 100, 0)
        v.addStretch(1)

        # Eyes
        v = self.new_tab("Eyes")
        f = self.group(v, "Eyes (face landmarks)")
        for k, lbl in (("whiten", "Eye whites brighten"), ("brighten", "Eye clarity / brighten"),
                       ("iris", "Iris enhance"), ("catchlight", "Catchlight"),
                       ("dark_circles", "Dark circles reduce"), ("color_amt", "Eye color change")):
            self.add_slider(f, "eyes." + k, lbl + " %", 0, 100, 0)
        self.add_slider(f, "eyes.redeye", "Red-eye removal %", 0, 100, 0)
        self.add_color(f, "eyes.color", "New eye color", "#6b4423")
        v.addStretch(1)

        # Teeth & Lips
        v = self.new_tab("Teeth & Lips")
        f = self.group(v, "Teeth")
        self.add_slider(f, "teeth.whiten", "Teeth whitening %", 0, 100, 0)
        f = self.group(v, "Lips")
        self.add_slider(f, "lips.amt", "Lip color amount %", 0, 100, 0)
        self.add_color(f, "lips.color", "Lip color", "#c2185b")
        self.add_slider(f, "lips.brightness", "Lip brightness %", 0, 100, 0)
        self.add_slider(f, "lips.gloss", "Lip gloss %", 0, 100, 0)
        v.addStretch(1)

        # Makeup
        v = self.new_tab("Makeup")
        f = self.group(v, "Makeup (face landmarks)")
        self.add_slider(f, "makeup.foundation", "Foundation (even + brighten) %", 0, 100, 0)
        self.add_slider(f, "makeup.blush", "Blush %", 0, 100, 0)
        self.add_color(f, "makeup.blush_color", "Blush color", "#e57373")
        self.add_slider(f, "makeup.contour", "Contour %", 0, 100, 0)
        self.add_slider(f, "makeup.shadow", "Eyeshadow %", 0, 100, 0)
        self.add_color(f, "makeup.shadow_color", "Eyeshadow color", "#8d6e63")
        self.add_slider(f, "makeup.liner", "Eyeliner %", 0, 100, 0)
        self.add_slider(f, "makeup.lashes", "Eyelashes %", 0, 100, 0)
        self.add_slider(f, "makeup.brows", "Eyebrows %", 0, 100, 0)
        v.addStretch(1)

        # Hair
        v = self.new_tab("Hair")
        f = self.group(v, "Hair (AI mask)")
        self.add_slider(f, "hair.color_amt", "Hair color change %", 0, 100, 0)
        self.add_color(f, "hair.color", "New hair color", "#5d3a1a")
        self.add_slider(f, "hair.lum", "Hair lighter / darker", -100, 100, 0)
        self.add_slider(f, "hair.shine", "Hair detail / shine %", 0, 100, 0)
        self.add_slider(f, "hair.flyaway", "Stray hair clean %", 0, 100, 0)
        v.addStretch(1)

        # Reshape & Clothes
        v = self.new_tab("Reshape & Clothes")
        f = self.group(v, "Face reshape (small amounts look natural)")
        self.add_slider(f, "reshape.slim", "Face slim %", 0, 100, 0)
        self.add_slider(f, "reshape.jaw", "Jawline %", 0, 100, 0)
        self.add_slider(f, "reshape.chin", "Chin shorter %", -100, 100, 0)
        self.add_slider(f, "reshape.eyes", "Eyes bigger %", 0, 100, 0)
        self.add_slider(f, "reshape.nose", "Nose slim %", 0, 100, 0)
        self.add_slider(f, "reshape.lips", "Lips bigger %", -100, 100, 0)
        f = self.group(v, "Clothes")
        self.add_slider(f, "cloth.wrinkles", "Wrinkle smoothing %", 0, 100, 0)
        v.addStretch(1)

        # Background
        v = self.new_tab("Background")
        f = self.group(v, "Replace background (AI cutout)")
        self.add_combo(f, "bg.mode", "Background", ["None", "Solid color", "Gradient", "Photo"], "None")
        self.add_color(f, "bg.color", "Color / gradient top", "#ffffff")
        self.add_color(f, "bg.color2", "Gradient bottom", "#bdbdbd")
        self.add_file(f, "bg.file", "Background photo")
        self.add_slider(f, "bg.blur", "Blur new background %", 0, 100, 0)
        self.add_slider(f, "bg.feather", "Edge softness", 0, 100, 20)
        f = self.group(v, "Move subject")
        self.add_slider(f, "bg.scale", "Scale %", 30, 200, 100)
        self.add_slider(f, "bg.dx", "Move left / right", -50, 50, 0)
        self.add_slider(f, "bg.dy", "Move up / down", -50, 50, 0)
        self.add_slider(f, "bg.rotate", "Rotate °", -45, 45, 0)
        self.add_check(f, "bg.flip", "Flip horizontally", False)
        f = self.group(v, "Distractions")
        self.add_slider(f, "bg.remove_people", "Remove other people in background %", 0, 100, 0)
        v.addStretch(1)

        # Body
        v = self.new_tab("Body")
        f = self.group(v, "Body reshape (pose landmarks, keep amounts small)")
        for k, lbl in (("arms", "Arms slim"), ("waist", "Waist slim"), ("hips", "Hips slim"),
                       ("legs", "Legs slim"), ("shoulders", "Shoulders narrower")):
            self.add_slider(f, "body." + k, lbl + " %", 0, 100, 0)
        v.addStretch(1)

        # Adjust
        v = self.new_tab("Adjust")
        f = self.group(v, "Light")
        for k, lbl in (("exposure", "Exposure"), ("contrast", "Contrast"), ("highlights", "Highlights"),
                       ("shadows", "Shadows"), ("whites", "Whites"), ("blacks", "Blacks")):
            self.add_slider(f, "basic." + k, lbl, -100, 100, 0)
        f = self.group(v, "Color")
        for k, lbl in (("temp", "Temperature"), ("tint", "Tint"), ("saturation", "Saturation"),
                       ("vibrance", "Vibrance")):
            self.add_slider(f, "basic." + k, lbl, -100, 100, 0)
        v.addStretch(1)

        # HSL
        v = self.new_tab("HSL")
        for name, _, _ in adjust.HSL_BANDS:
            f = self.group(v, name.capitalize())
            self.add_slider(f, "hsl.%s.hue" % name, "Hue", -100, 100, 0)
            self.add_slider(f, "hsl.%s.sat" % name, "Saturation", -100, 100, 0)
            self.add_slider(f, "hsl.%s.lum" % name, "Luminance", -100, 100, 0)

        # Curves + grade + D&B
        v = self.new_tab("Curves & Grade")
        f = self.group(v, "Tone curve")
        for k in ("shadows", "mids", "highlights"):
            self.add_slider(f, "curve." + k, k.capitalize(), -100, 100, 0)
        for z in ("shadows", "mids", "highlights"):
            f = self.group(v, "Color grade: " + z)
            self.add_slider(f, "grade.%s.hue" % z, "Hue °", 0, 360, 0)
            self.add_slider(f, "grade.%s.amt" % z, "Amount", 0, 100, 0)
        f = self.group(v, "Auto dodge & burn")
        self.add_slider(f, "dnb.even", "Light even % (subject)", 0, 100, 0)
        self.add_slider(f, "dnb.contour", "Contour / local contrast %", 0, 100, 0)
        v.addStretch(1)

        # Effects
        v = self.new_tab("Effects")
        f = self.group(v, "Creative")
        for k, lbl in (("glow", "Soft glow"), ("black_mist", "Black mist"), ("white_mist", "White mist"),
                       ("halation", "Halation"), ("bgblur", "Background blur (AI mask)")):
            self.add_slider(f, "fx." + k, lbl, 0, 100, 0)
        f = self.group(v, "Motion / blur")
        self.add_slider(f, "fx.radial", "Radial (spin) blur", 0, 100, 0)
        self.add_slider(f, "fx.zoom", "Zoom blur", 0, 100, 0)
        f = self.group(v, "Vignette")
        self.add_slider(f, "fx.vignette", "Amount (- light / + dark)", -100, 100, 0)
        self.add_slider(f, "fx.vsize", "Size", 0, 100, 50)
        self.add_slider(f, "fx.vfeather", "Feather", 0, 100, 60)
        f = self.group(v, "Sharpen")
        self.add_slider(f, "sharp.amount", "Amount", 0, 100, 0)
        self.add_slider(f, "sharp.radius", "Radius", 1, 30, 10)
        self.add_check(f, "sharp.skinsafe", "Skin safe (less sharpening on skin)", True)
        v.addStretch(1)

        # Crop
        v = self.new_tab("Crop")
        f = self.group(v, "Crop / straighten")
        self.add_slider(f, "geo.angle", "Straighten °", -150, 150, 0, 0.1)
        self.add_combo(f, "geo.aspect", "Aspect ratio", ASPECTS, "Original")
        self.add_check(f, "geo.subject_crop", "Center crop on subject (AI)", False)
        v.addStretch(1)

        # Export
        v = self.new_tab("Export")
        f = self.group(v, "Output")
        self.add_combo(f, "out.fmt", "Format", ["Same", "JPG", "PNG", "TIFF"], "Same")
        self.add_slider(f, "out.quality", "JPEG quality", 50, 100, 100)
        self.add_spin(f, "out.long_edge", "Long edge px (0 = original size)", 0, 20000, 0)
        self.add_check(f, "out.keep16", "Keep 16-bit (TIFF/PNG)", True)
        self.add_combo(f, "out.upscale", "AI upscale (Best = very slow)", ["Off", "x2 Fast", "x3 Fast", "x4 Fast", "x2 Best"], "Off")
        self.add_check(f, "out.exif", "Keep camera info (EXIF) in JPG", True)
        self.add_text(f, "out.suffix", "File name suffix", "_edit")
        v.addStretch(1)

    # ------------------------------------------------------------ settings
    def flat(self):
        out = {}
        for p, (kind, w, scale, d) in self.ctrl.items():
            if kind == "slider":
                out[p] = w.value() * scale
            elif kind == "check":
                out[p] = w.isChecked()
            elif kind == "combo":
                out[p] = w.currentText()
            elif kind == "spin":
                out[p] = w.value()
            elif kind == "color":
                out[p] = w.text()
            else:
                out[p] = w.text()
        return out

    def settings(self):
        return nest(self.flat())

    def apply_flat(self, flat):
        for p, v in flat.items():
            if p not in self.ctrl:
                continue
            kind, w, scale, d = self.ctrl[p]
            if kind == "slider":
                w.setValue(int(round(v / scale)))
            elif kind == "check":
                w.setChecked(bool(v))
            elif kind == "combo":
                w.setCurrentText(str(v))
            elif kind == "spin":
                w.setValue(int(v))
            elif kind == "color":
                w.setText(str(v))
                w.setStyleSheet("background:%s;color:#fff;padding:4px;" % str(v))
            else:
                w.setText(str(v))

    def reset_all(self):
        self.apply_flat({p: (d * s if k == "slider" else d) for p, (k, w, s, d) in self.ctrl.items()})

    def save_preset(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save preset", "preset.json", "Preset (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.flat(), f, indent=1)

    def load_preset(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load preset", "", "Preset (*.json)")
        if p:
            with open(p, encoding="utf-8") as f:
                self.apply_flat(json.load(f))

    # ------------------------------------------------------------ files
    def status(self):
        self.info.setText("Reference: %s | Photos: %d | Output: %s" % (
            os.path.basename(self.ref_path) if self.ref_path else "-", len(self.files), self.out_dir or "-"))

    def pick_ref(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Reference", "", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
        if p:
            self.ref_path = p
            self.status()
            self.schedule()

    def pick_in(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Photos folder")
        if d:
            self.files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(EXTS)]
            self.cmb.blockSignals(True)
            self.cmb.clear()
            self.cmb.addItems([os.path.basename(f) for f in self.files])
            self.cmb.blockSignals(False)
            self._pv = {}
            if not self.out_dir:
                self.out_dir = os.path.join(d, "edited")
            self.status()
            self.schedule()

    def pick_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.out_dir = d
            self.status()

    def ref_lab(self):
        if not self.ref_path:
            return None
        if self._ref[0] != self.ref_path:
            rgb, _ = core.load(self.ref_path)
            self._ref = (self.ref_path, core.to_lab(core.down(rgb, 800)))
        return self._ref[1]

    # ------------------------------------------------------------ preview / run
    def schedule(self, *_):
        if self.auto.isChecked() and self.files:
            self.timer.start(500)

    def do_preview(self):
        if not self.files or self.busy:
            return
        self.busy = True
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            path = self.files[max(0, self.cmb.currentIndex())]
            if self._pv.get("path") != path:
                rgb, _ = core.load(path)
                self._pv = {"path": path, "small": core.down(rgb, 900), "cache": {}}
            small = self._pv["small"]
            S = self.settings()
            res, _ = core.pipeline(small, self.ref_lab(), S, S["mode"], cache=self._pv["cache"])
            h = small.shape[0]
            res2 = cv2.resize(res, (max(1, int(res.shape[1] * h / res.shape[0])), h))
            both = np.concatenate([small, res2], axis=1)
            pm = QtGui.QPixmap.fromImage(qimg(both)).scaled(
                self.preview.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            self.preview.setPixmap(pm)
        except Exception as e:
            self.preview.setText("Error: %s" % e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.busy = False

    def do_run(self):
        if not self.files:
            QtWidgets.QMessageBox.information(self, "EranMatch", "Photos folder select karanna.")
            return
        S = self.settings()
        o = S["out"]
        os.makedirs(self.out_dir, exist_ok=True)
        ref = self.ref_lab()
        self.bar.setMaximum(len(self.files))
        self.bar.setValue(0)
        errors = []
        for i, f in enumerate(self.files, 1):
            try:
                rgb, dt = core.load(f)
                res, _ = core.pipeline(rgb, ref, S, S["mode"])
                up = o.get("upscale", "Off")
                if up != "Off":
                    res = upscale.upscale(res, int(up[1]), "Best" if "Best" in up else "Fast")
                name = os.path.splitext(os.path.basename(f))[0] + o["suffix"]
                ext = os.path.splitext(f)[1]
                outp = core.save(os.path.join(self.out_dir, name + ext), res, dt,
                                 o["fmt"], o["quality"], o["long_edge"], o["keep16"])
                if o.get("exif", True):
                    exif.copy_metadata(f, outp)
            except Exception as e:
                errors.append("%s: %s" % (os.path.basename(f), e))
            self.bar.setValue(i)
            QtWidgets.QApplication.processEvents()
        msg = "Done: %d photos -> %s" % (len(self.files) - len(errors), self.out_dir)
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(errors[:10])
        QtWidgets.QMessageBox.information(self, "EranMatch", msg)

    def apply_look(self, name):
        look = looks.LOOKS.get(name)
        if not look:
            return
        base = {p: (d * sc if k == "slider" else d) for p, (k, w, sc, d) in self.ctrl.items()
                if p.startswith(looks.DOMAIN)}
        base.update(look)
        self.apply_flat(base)

    def open_cull(self):
        dlg = CullDialog(self, os.path.dirname(self.files[0]) if self.files else None)
        dlg.exec()

    def do_lut(self):
        if not self.files or not self.ref_path:
            QtWidgets.QMessageBox.information(self, "EranMatch", "LUT ekata photos + reference ona.")
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save LUT", "match.cube", "LUT (*.cube)")
        if not p:
            return
        rgb, _ = core.load(self.files[max(0, self.cmb.currentIndex())])
        M = self.settings()["match"]
        _, P = core.run_match(core.down(rgb, 400), self.ref_lab(), M)
        core.export_cube(p, P, M)
        QtWidgets.QMessageBox.information(self, "EranMatch", "Color match LUT saved.")


def selftest(path):
    """EranMatch.exe --selftest photo.jpg : checks AI mask, face landmarks and the whole pipeline"""
    app = QtWidgets.QApplication(sys.argv)
    w = Main()
    f = w.flat()
    f.update({"rt.on": True, "eyes.whiten": 40, "lips.amt": 25, "hair.color_amt": 40,
              "makeup.blush": 25, "fx.bgblur": 20,
              "reshape.slim": 30, "reshape.eyes": 20, "cloth.wrinkles": 40})
    w.apply_flat(f)
    rgb, _ = core.load(path)
    small = core.down(rgb, 1000)
    out, _ = core.pipeline(small, None, w.settings(), "Both")
    ok = out.shape == small.shape and float(abs(out - small).mean()) > 0
    print("SELFTEST", "OK" if ok else "NO CHANGE", out.shape)
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest(sys.argv[sys.argv.index("--selftest") + 1]))
    app = QtWidgets.QApplication(sys.argv)
    w = Main()
    w.show()
    sys.exit(app.exec())
