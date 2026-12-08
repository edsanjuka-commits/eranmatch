"""
Eranbiz Studio - main window.
Library | Edit workspace (photo viewer, filmstrip, tool panels) | Workflow | Asset Hub, dark and light theme,
per photo settings, sync, undo/redo, background preview thread (the window never freezes).
"""
import os
import sys
import json
import numpy as np
import cv2
from PySide6 import QtWidgets, QtGui, QtCore

import core
import exif
import upscale
import looks
from controls import ControlsMixin, nest
from cull_dialog import CullDialog
import ui_kit
from ui_kit import Toggle, SliderRow, Section, Histogram, Viewer

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
PREVIEW = 1100

SHORT = {"Match": "AI Color", "Retouch": "Portrait", "Eyes": "Eyes", "Teeth & Lips": "Mouth", "Makeup": "Makeup",
         "Hair": "Hair", "Reshape & Clothes": "Reshape", "Background": "Backdrop", "Body": "Body",
         "Adjust": "Color", "HSL": "HSL", "Curves & Grade": "Curves", "Effects": "Effects", "Crop": "Crop",
         "Export": "Export"}
TITLES = {"Match": "AI Color Match", "Retouch": "Portrait Retouching", "Eyes": "Eyes", "Teeth & Lips": "Teeth & Lips",
          "Makeup": "Makeup", "Hair": "Hair", "Reshape & Clothes": "Reshape & Clothes", "Background": "Background",
          "Body": "Body Reshape", "Adjust": "Color Adjustments", "HSL": "Selective Color (HSL)",
          "Curves & Grade": "Curves & Color Grading", "Effects": "Effects", "Crop": "Crop & Straighten",
          "Export": "Export Settings"}


def qimg(rgb):
    u = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    h, w = u.shape[:2]
    return QtGui.QImage(u.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def make_thumb(path, size=240):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        flag = cv2.IMREAD_REDUCED_COLOR_4 if path.lower().endswith((".jpg", ".jpeg")) else cv2.IMREAD_COLOR
        im = cv2.imdecode(data, flag)
        if im is None:
            im = cv2.imdecode(data, cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        s = size / max(h, w)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return qimg(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    except Exception:
        return QtGui.QImage(size, size, QtGui.QImage.Format_RGB888)


def icon_of(pm):
    ic = QtGui.QIcon()
    for mode in (QtGui.QIcon.Normal, QtGui.QIcon.Selected, QtGui.QIcon.Active, QtGui.QIcon.Disabled):
        ic.addPixmap(pm, mode)
    return ic


def presets_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "EranMatch", "presets")
    os.makedirs(d, exist_ok=True)
    return d


class PreviewWorker(QtCore.QThread):
    done = QtCore.Signal(object, object, bool)

    def __init__(self, rgb, ref, S, mode, cache):
        super().__init__()
        self.rgb, self.ref, self.S, self.mode, self.cache = rgb, ref, S, mode, cache

    def run(self):
        try:
            out, _ = core.pipeline(self.rgb, self.ref, self.S, self.mode, self.cache)
            h = np.stack([np.histogram(out[..., k], bins=64, range=(0, 1))[0] for k in range(3)]).astype(np.float32)
            self.done.emit(out, h, True)
        except Exception as e:  # never kill the UI because of a bad combination
            self.done.emit(repr(e), None, False)


class WarmupWorker(QtCore.QThread):
    """loads the AI models in the background so the first slider move is not slow"""

    def run(self):
        try:
            with core._LOCK:
                import segment
                import face
                import body
                segment._session()
                face._mesh()
                body._model()
        except Exception:
            pass


class ExportWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int, str)
    finished_all = QtCore.Signal(list)

    def __init__(self, jobs, ref, out_dir):
        super().__init__()
        self.jobs, self.ref, self.out_dir = jobs, ref, out_dir
        self.cancel = False

    def run(self):
        errors = []
        os.makedirs(self.out_dir, exist_ok=True)
        for n, (path, S) in enumerate(self.jobs, 1):
            if self.cancel:
                break
            self.progress.emit(n - 1, len(self.jobs), os.path.basename(path))
            try:
                o = S["out"]
                rgb, dt = core.load(path)
                res, _ = core.pipeline(rgb, self.ref, S, S["mode"])
                up = o.get("upscale", "Off")
                if up != "Off":
                    res = upscale.upscale(res, int(up[1]), "Best" if "Best" in up else "Fast")
                name = os.path.splitext(os.path.basename(path))[0] + o["suffix"]
                ext = os.path.splitext(path)[1]
                outp = core.save(os.path.join(self.out_dir, name + ext), res, dt,
                                 o["fmt"], o["quality"], o["long_edge"], o["keep16"])
                if o.get("exif", True):
                    exif.copy_metadata(path, outp)
            except Exception as e:
                errors.append("%s: %s" % (os.path.basename(path), e))
        self.progress.emit(len(self.jobs), len(self.jobs), "")
        self.finished_all.emit(errors)


class Studio(ControlsMixin, QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eranbiz Studio")
        self.resize(1440, 900)
        self.settings_store = QtCore.QSettings("Eranbiz", "Studio")
        self.theme = self.settings_store.value("theme", "dark")
        self.ctrl, self.toggles = {}, []
        self.photos, self.cur, self.filter = [], -1, "all"
        self.ref_path, self.out_dir, self._ref = None, self.settings_store.value("out_dir", None), (None, None)
        self.preview_rgb, self.cache, self.worker, self.pending = None, {}, None, False
        self._loading, self.hist, self.hidx, self.clip = False, [], -1, None
        self.exporter = None

        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.request_preview)
        self.hist_timer = QtCore.QTimer(self)
        self.hist_timer.setSingleShot(True)
        self.hist_timer.setInterval(450)
        self.hist_timer.timeout.connect(self.commit_history)

        self.build_ui()
        self.defaults = {p: (d * s if k == "slider" else d) for p, (k, w, s, d) in self.ctrl.items()}
        self.apply_theme(self.theme)
        self.build_menu()
        self.show_page(0)
        self.statusBar().showMessage("Create New to add photos, or drop them in the window")
        self.warm = WarmupWorker()
        QtCore.QTimer.singleShot(1200, self.warm.start)

    # ================================================================== layout
    def build_ui(self):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- top bar
        top = QtWidgets.QWidget()
        top.setFixedHeight(48)
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(12, 0, 12, 0)
        self.btn_side = QtWidgets.QPushButton("≡")
        self.btn_side.setObjectName("ghost")
        self.btn_side.setFixedWidth(34)
        self.btn_side.setToolTip("Show / hide the side bar")
        self.logo = QtWidgets.QLabel()
        tl.addWidget(self.btn_side)
        tl.addWidget(self.logo)
        tl.addStretch(1)
        self.tab_lib = QtWidgets.QPushButton("Library")
        self.tab_edit = QtWidgets.QPushButton("Edit")
        for b in (self.tab_lib, self.tab_edit):
            b.setObjectName("tab")
            b.setCheckable(True)
            tl.addWidget(b)
        tl.addStretch(1)
        self.btn_theme = QtWidgets.QPushButton("Light mode")
        self.btn_theme.setObjectName("ghost")
        self.btn_export = QtWidgets.QPushButton("Export")
        self.btn_export.setObjectName("accent")
        self.btn_export.setFixedWidth(96)
        tl.addWidget(self.btn_theme)
        tl.addWidget(self.btn_export)
        outer.addWidget(top)

        # ---- body
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)
        self.sidebar = self.build_sidebar()
        body.addWidget(self.sidebar)
        self.stack = QtWidgets.QStackedWidget()
        body.addWidget(self.stack, 1)
        self.stack.addWidget(self.build_library())   # 0
        self.stack.addWidget(self.build_edit())      # 1
        self.stack.addWidget(self.build_workflow())  # 2
        self.stack.addWidget(self.build_assets())    # 3

        self.btn_side.clicked.connect(lambda: self.sidebar.setVisible(not self.sidebar.isVisible()))
        self.tab_lib.clicked.connect(lambda: self.show_page(0))
        self.tab_edit.clicked.connect(lambda: self.show_page(1))
        self.btn_theme.clicked.connect(lambda: self.apply_theme("light" if self.theme == "dark" else "dark"))
        self.btn_export.clicked.connect(self.export_dialog)

    def build_sidebar(self):
        w = QtWidgets.QWidget()
        w.setFixedWidth(210)
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(4)
        b = QtWidgets.QPushButton("+  Create New")
        b.setObjectName("accent")
        b.setFixedHeight(36)
        b.clicked.connect(self.open_files)
        v.addWidget(b)
        v.addSpacing(8)
        self.nav = {}
        for key, text, page in (("home", "Home", 0), ("workflow", "Workflow", 2), ("assets", "Asset Hub", 3)):
            n = QtWidgets.QPushButton(text)
            n.setObjectName("nav")
            n.setCheckable(True)
            n.clicked.connect(lambda _, p=page, k=key: (self.set_filter("all") if k == "home" else None, self.show_page(p)))
            v.addWidget(n)
            self.nav[key] = n
        v.addSpacing(10)
        lab = QtWidgets.QLabel("My Space")
        lab.setObjectName("mute")
        v.addWidget(lab)
        self.space = {}
        for key, text in (("all", "Projects"), ("star", "Collection"), ("bin", "Bin")):
            n = QtWidgets.QPushButton(text)
            n.setObjectName("nav")
            n.setCheckable(True)
            n.clicked.connect(lambda _, k=key: (self.set_filter(k), self.show_page(0)))
            v.addWidget(n)
            self.space[key] = n
        v.addStretch(1)
        self.btn_cull = QtWidgets.QPushButton("Photo culling...")
        self.btn_cull.clicked.connect(self.open_cull)
        v.addWidget(self.btn_cull)
        return w

    # ---------------------------------------------------------------- library page
    def build_library(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(18, 14, 18, 10)
        head = QtWidgets.QHBoxLayout()
        self.lib_title = QtWidgets.QLabel("Photos")
        self.lib_title.setObjectName("title")
        head.addWidget(self.lib_title)
        head.addStretch(1)
        for text, fn in (("Select all", lambda: self.lib.selectAll()), ("★ Star", self.toggle_star),
                         ("Remove / Restore", self.toggle_bin), ("Open folder...", self.open_folder)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            head.addWidget(b)
        v.addLayout(head)
        self.lib = QtWidgets.QListWidget()
        self.lib.setViewMode(QtWidgets.QListView.IconMode)
        self.lib.setResizeMode(QtWidgets.QListView.Adjust)
        self.lib.setIconSize(QtCore.QSize(190, 190))
        self.lib.setGridSize(QtCore.QSize(214, 232))
        self.lib.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.lib.setMovement(QtWidgets.QListView.Static)
        self.lib.setSpacing(4)
        self.lib.itemDoubleClicked.connect(lambda it: self.open_in_edit(it.data(QtCore.Qt.UserRole)))
        v.addWidget(self.lib, 1)
        self.lib_hint = QtWidgets.QLabel("Drop photos here or press  Create New  (JPG, PNG, TIFF, WebP)")
        self.lib_hint.setObjectName("mute")
        self.lib_hint.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(self.lib_hint)
        page.setAcceptDrops(True)
        page.dragEnterEvent = lambda e: e.acceptProposedAction() if e.mimeData().hasUrls() else None
        page.dropEvent = lambda e: self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])
        return page

    # ---------------------------------------------------------------- edit page
    def build_edit(self):
        page = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(page)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # presets (looks) panel
        self.looks_panel = QtWidgets.QWidget()
        self.looks_panel.setFixedWidth(230)
        lv = QtWidgets.QVBoxLayout(self.looks_panel)
        lv.setContentsMargins(10, 10, 6, 10)
        t = QtWidgets.QLabel("Presets")
        t.setObjectName("title")
        lv.addWidget(t)
        self.looks_list = QtWidgets.QListWidget()
        self.looks_list.itemClicked.connect(lambda it: self.apply_named(it.text()))
        lv.addWidget(self.looks_list, 1)
        self.looks_panel.setVisible(False)
        h.addWidget(self.looks_panel)

        # centre: toolbar, viewer, filmstrip
        mid = QtWidgets.QVBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)
        tb = QtWidgets.QHBoxLayout()
        tb.setContentsMargins(10, 6, 10, 6)
        self.btn_presets = QtWidgets.QPushButton("Presets")
        self.btn_presets.setCheckable(True)
        self.btn_undo = QtWidgets.QPushButton("Undo")
        self.btn_redo = QtWidgets.QPushButton("Redo")
        tb.addWidget(self.btn_presets)
        tb.addWidget(self.btn_undo)
        tb.addWidget(self.btn_redo)
        tb.addStretch(1)
        self.seg = {}
        for key, text in (("split", "Original | After"), ("before", "Original"), ("after", "After")):
            b = QtWidgets.QPushButton(text)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.clicked.connect(lambda _, k=key: self.set_view(k))
            tb.addWidget(b)
            self.seg[key] = b
        self.btn_fit = QtWidgets.QPushButton("Fit")
        tb.addWidget(self.btn_fit)
        tb.addStretch(1)
        self.btn_reset = QtWidgets.QPushButton("Reset")
        tb.addWidget(self.btn_reset)
        mid.addLayout(tb)
        self.viewer = Viewer()
        mid.addWidget(self.viewer, 1)
        self.film = QtWidgets.QListWidget()
        self.film.setFlow(QtWidgets.QListView.LeftToRight)
        self.film.setWrapping(False)
        self.film.setViewMode(QtWidgets.QListView.IconMode)
        self.film.setIconSize(QtCore.QSize(70, 70))
        self.film.setFixedHeight(104)
        self.film.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.film.setMovement(QtWidgets.QListView.Static)
        self.film.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        mid.addWidget(self.film)
        h.addLayout(mid, 1)

        # right: histogram + tool panel + strip
        right = QtWidgets.QWidget()
        right.setObjectName("panel")
        right.setFixedWidth(430)
        rl = QtWidgets.QHBoxLayout(right)
        rl.setContentsMargins(6, 6, 6, 6)
        rl.setSpacing(4)
        left = QtWidgets.QVBoxLayout()
        self.hist_w = Histogram()
        left.addWidget(self.hist_w)
        self.panel_stack = QtWidgets.QStackedWidget()
        left.addWidget(self.panel_stack, 1)
        bb = QtWidgets.QHBoxLayout()
        self.btn_savep = QtWidgets.QPushButton("Save Preset")
        self.btn_sync = QtWidgets.QPushButton("Sync")
        self.btn_sync.setObjectName("accent")
        bb.addWidget(self.btn_savep, 1)
        bb.addWidget(self.btn_sync, 1)
        left.addLayout(bb)
        rl.addLayout(left, 1)
        sw = QtWidgets.QWidget()
        sw.setObjectName("flat")
        sw.setFixedWidth(64)
        self.strip_layout = QtWidgets.QVBoxLayout(sw)
        self.strip_layout.setContentsMargins(0, 0, 0, 0)
        self.strip_layout.setSpacing(2)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(sw)
        sc.setFixedWidth(70)
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        rl.addWidget(sc)
        self.strip_group = QtWidgets.QButtonGroup(self)
        self.strip_group.setExclusive(True)
        h.addWidget(right)
        self.build_tabs()
        self.strip_layout.addStretch(1)
        first = self.strip_group.button(1) or self.strip_group.buttons()[0]
        first.setChecked(True)
        self.panel_stack.setCurrentIndex(self.strip_group.id(first))

        self.btn_presets.toggled.connect(self.looks_panel.setVisible)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_fit.clicked.connect(self.viewer.fit)
        self.btn_reset.clicked.connect(self.reset_all)
        self.btn_savep.clicked.connect(self.save_preset_named)
        self.btn_sync.clicked.connect(self.sync_settings)
        self.film.currentItemChanged.connect(self.film_changed)
        self.viewer.filesDropped.connect(self.add_paths)
        self.set_view("split")
        self.refill_looks()
        return page

    # ---------------------------------------------------------------- workflow + asset hub pages
    def build_workflow(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(40, 30, 40, 30)
        t = QtWidgets.QLabel("Workflow")
        t.setObjectName("title")
        t.setStyleSheet("font-size:18px;")
        v.addWidget(t)
        sub = QtWidgets.QLabel("Edit one photo, sync the settings to the rest, export the whole set.")
        sub.setObjectName("mute")
        v.addWidget(sub)
        v.addSpacing(14)
        card = QtWidgets.QWidget()
        card.setObjectName("panel")
        card.setMaximumWidth(640)
        cl = QtWidgets.QVBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(10)
        self.lbl_ref = QtWidgets.QLabel("Reference photo: none (optional, used by AI Color Match and skin tone match)")
        b_ref = QtWidgets.QPushButton("Choose reference photo...")
        b_clr = QtWidgets.QPushButton("Clear reference")
        self.lbl_out = QtWidgets.QLabel("")
        b_out = QtWidgets.QPushButton("Choose output folder...")
        b_sync = QtWidgets.QPushButton("Sync current settings to all photos")
        b_all = QtWidgets.QPushButton("Export all photos")
        b_all.setObjectName("accent")
        b_ref.clicked.connect(self.pick_ref)
        b_clr.clicked.connect(lambda: self.set_ref(None))
        b_out.clicked.connect(self.pick_out)
        b_sync.clicked.connect(lambda: self.sync_settings(all_photos=True))
        b_all.clicked.connect(lambda: self.start_export(list(range(len(self.photos)))))
        for w in (self.lbl_ref, b_ref, b_clr, self.lbl_out, b_out, b_sync, b_all):
            cl.addWidget(w)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setFixedHeight(6)
        cl.addWidget(self.bar)
        v.addWidget(card)
        v.addStretch(1)
        self.update_labels()
        return page

    def build_assets(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(40, 30, 40, 30)
        t = QtWidgets.QLabel("Asset Hub")
        t.setObjectName("title")
        t.setStyleSheet("font-size:18px;")
        v.addWidget(t)
        sub = QtWidgets.QLabel("Looks and your saved presets. Double click to apply to the photo you are editing.")
        sub.setObjectName("mute")
        v.addWidget(sub)
        self.assets_list = QtWidgets.QListWidget()
        self.assets_list.itemDoubleClicked.connect(lambda it: (self.apply_named(it.text()), self.show_page(1)))
        v.addWidget(self.assets_list, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Apply", lambda: self.assets_list.currentItem() and self.apply_named(self.assets_list.currentItem().text())),
                         ("Save current settings as preset...", self.save_preset_named),
                         ("Delete preset", self.delete_preset),
                         ("Import preset (.json)...", self.load_preset)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        return page

    # ================================================================== menu
    def build_menu(self):
        mb = self.menuBar()

        def act(menu, text, fn, key=None):
            a = QtGui.QAction(text, self)
            if key:
                a.setShortcut(QtGui.QKeySequence(key))
            a.triggered.connect(lambda *_: fn())
            menu.addAction(a)
            return a

        m = mb.addMenu("File")
        act(m, "Open images...", self.open_files, "Ctrl+O")
        act(m, "Open folder...", self.open_folder, "Ctrl+Shift+O")
        m.addSeparator()
        act(m, "Choose reference photo...", self.pick_ref)
        act(m, "Output folder...", self.pick_out)
        m.addSeparator()
        act(m, "Export...", self.export_dialog, "Ctrl+E")
        act(m, "Export colour match LUT (.cube)...", self.do_lut)
        m.addSeparator()
        act(m, "Exit", self.close, "Ctrl+Q")
        m = mb.addMenu("Edit")
        act(m, "Undo", self.undo, "Ctrl+Z")
        act(m, "Redo", self.redo, "Ctrl+Y")
        m.addSeparator()
        act(m, "Copy settings", self.copy_settings, "Ctrl+Shift+C")
        act(m, "Paste settings", self.paste_settings, "Ctrl+Shift+V")
        act(m, "Reset all", self.reset_all)
        m = mb.addMenu("Photo")
        act(m, "Star / unstar", self.toggle_star, "S")
        act(m, "Remove / restore", self.toggle_bin, "Delete")
        act(m, "Sync settings to all photos", lambda: self.sync_settings(all_photos=True), "Ctrl+Shift+S")
        m.addSeparator()
        act(m, "Photo culling...", self.open_cull)
        act(m, "Load preset file...", self.load_preset)
        m = mb.addMenu("View")
        act(m, "Dark / light mode", lambda: self.apply_theme("light" if self.theme == "dark" else "dark"), "Ctrl+T")
        act(m, "Original | After", lambda: self.set_view("split"), "1")
        act(m, "Original only", lambda: self.set_view("before"), "2")
        act(m, "After only", lambda: self.set_view("after"), "3")
        act(m, "Fit to window", self.viewer.fit, "0")
        act(m, "Show / hide side bar", lambda: self.sidebar.setVisible(not self.sidebar.isVisible()), "Ctrl+B")
        m = mb.addMenu("Window")
        act(m, "Library", lambda: self.show_page(0), "Ctrl+1")
        act(m, "Edit", lambda: self.show_page(1), "Ctrl+2")
        act(m, "Workflow", lambda: self.show_page(2), "Ctrl+3")
        act(m, "Asset Hub", lambda: self.show_page(3), "Ctrl+4")
        m = mb.addMenu("Help")
        act(m, "About", lambda: QtWidgets.QMessageBox.information(
            self, "Eranbiz Studio", "Eranbiz Studio\nPhoto retouching, colour and batch export for Eranbiz Studio."))

    # ================================================================== control builders (used by build_tabs)
    def new_tab(self, name):
        page = QtWidgets.QWidget()
        page.setObjectName("flat")
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(6, 6, 6, 10)
        v.setSpacing(4)
        t = QtWidgets.QLabel(TITLES.get(name, name))
        t.setObjectName("title")
        t.setStyleSheet("font-size:14px;padding:4px 2px 6px 2px;")
        v.addWidget(t)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        sc.setWidget(page)
        idx = self.panel_stack.addWidget(sc)
        btn = QtWidgets.QPushButton(SHORT.get(name, name))
        btn.setObjectName("strip")
        btn.setCheckable(True)
        btn.setToolTip(TITLES.get(name, name))
        btn.setFixedHeight(46)
        self.strip_group.addButton(btn, idx)
        self.strip_layout.addWidget(btn)
        btn.clicked.connect(lambda _, i=idx: self.panel_stack.setCurrentIndex(i))
        return v

    def group(self, vbox, title):
        s = Section(title)
        vbox.addWidget(s)
        return s

    def add_slider(self, form, path, label, lo, hi, d, scale=1.0):
        row = SliderRow(label, lo, hi, d, scale)
        row.slider.valueChanged.connect(self.schedule)
        form.add(row)
        self.ctrl[path] = ("slider", row.slider, scale, d)

    def add_check(self, form, path, label, d=False):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 4, 0, 4)
        t = Toggle()
        t.setChecked(d)
        self.toggles.append(t)
        h.addWidget(QtWidgets.QLabel(label), 1)
        h.addWidget(t)
        t.toggled.connect(self.schedule)
        form.add(w)
        self.ctrl[path] = ("check", t, 1, d)

    def _labeled(self, form, label, widget):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 3, 0, 3)
        v.setSpacing(3)
        v.addWidget(QtWidgets.QLabel(label))
        v.addWidget(widget)
        form.add(w)

    def add_combo(self, form, path, label, items, d=None):
        c = QtWidgets.QComboBox()
        c.addItems(items)
        if d:
            c.setCurrentText(d)
        c.currentIndexChanged.connect(self.schedule)
        self._labeled(form, label, c)
        self.ctrl[path] = ("combo", c, 1, d or items[0])

    def add_color(self, form, path, label, d):
        b = QtWidgets.QPushButton(d)
        b.setStyleSheet("background:%s;color:#fff;padding:6px;border-radius:7px;" % d)

        def pick():
            col = QtWidgets.QColorDialog.getColor(QtGui.QColor(b.text()), self)
            if col.isValid():
                b.setText(col.name())
                b.setStyleSheet("background:%s;color:#fff;padding:6px;border-radius:7px;" % col.name())
                self.schedule()

        b.clicked.connect(pick)
        self._labeled(form, label, b)
        self.ctrl[path] = ("color", b, 1, d)

    def add_file(self, form, path, label):
        b = QtWidgets.QPushButton("(none)")

        def pick():
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, label, "", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
            if p:
                b.setText(p)
                self.schedule()

        b.clicked.connect(pick)
        self._labeled(form, label, b)
        self.ctrl[path] = ("file", b, 1, "(none)")

    def add_spin(self, form, path, label, lo, hi, d):
        s = QtWidgets.QSpinBox()
        s.setRange(lo, hi)
        s.setValue(d)
        s.valueChanged.connect(self.schedule)
        self._labeled(form, label, s)
        self.ctrl[path] = ("spin", s, 1, d)

    def add_text(self, form, path, label, d):
        e = QtWidgets.QLineEdit(d)
        e.textChanged.connect(self.schedule)
        self._labeled(form, label, e)
        self.ctrl[path] = ("text", e, 1, d)

    # ================================================================== theme / pages / view
    def apply_theme(self, name):
        self.theme = name
        self.settings_store.setValue("theme", name)
        QtWidgets.QApplication.instance().setStyleSheet(ui_kit.qss(name))
        self.logo.setPixmap(ui_kit.logo_pixmap(name, 30))
        for t in self.toggles:
            t.theme = name
            t.update()
        self.viewer.theme = self.hist_w.theme = name
        self.viewer.update()
        self.hist_w.update()
        self.btn_theme.setText("Light mode" if name == "dark" else "Dark mode")

    def show_page(self, i):
        self.stack.setCurrentIndex(i)
        self.tab_lib.setChecked(i == 0)
        self.tab_edit.setChecked(i == 1)
        self.sidebar.setVisible(i != 1)
        self.nav["home"].setChecked(i == 0)
        self.nav["workflow"].setChecked(i == 2)
        self.nav["assets"].setChecked(i == 3)
        if i == 3:
            self.refill_assets()

    def set_view(self, k):
        for key, b in self.seg.items():
            b.setChecked(key == k)
        self.viewer.set_mode(k)

    # ================================================================== photos
    def open_files(self):
        ps, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open photos", self.settings_store.value("last_dir", ""),
                                                       "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
        if ps:
            self.settings_store.setValue("last_dir", os.path.dirname(ps[0]))
            self.add_paths(ps)

    def open_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open folder", self.settings_store.value("last_dir", ""))
        if d:
            self.settings_store.setValue("last_dir", d)
            self.add_paths([d])

    def add_paths(self, paths):
        files = []
        for p in paths:
            if os.path.isdir(p):
                files += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(EXTS)]
            elif p.lower().endswith(EXTS):
                files.append(p)
        have = {ph["path"] for ph in self.photos}
        new = [f for f in files if f not in have]
        if not new:
            return
        dlg = QtWidgets.QProgressDialog("Loading photos...", None, 0, len(new), self)
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(400)
        for n, f in enumerate(new):
            self.photos.append(dict(path=f, thumb=QtGui.QPixmap.fromImage(make_thumb(f)), flat=None, star=False, bin=False))
            dlg.setValue(n + 1)
            QtWidgets.QApplication.processEvents()
        if not self.out_dir:
            self.out_dir = os.path.join(os.path.dirname(new[0]), "edited")
            self.update_labels()
        self.refresh_lists()
        if self.cur < 0:
            self.select(0)
        self.statusBar().showMessage("%d photos added" % len(new), 5000)

    def set_filter(self, k):
        self.filter = k
        for key, b in self.space.items():
            b.setChecked(key == k)
        self.refresh_lists()

    def refresh_lists(self):
        counts = dict(all=sum(1 for p in self.photos if not p["bin"]), star=sum(1 for p in self.photos if p["star"] and not p["bin"]),
                      bin=sum(1 for p in self.photos if p["bin"]))
        self.space["all"].setText("Projects  (%d)" % counts["all"])
        self.space["star"].setText("Collection  (%d)" % counts["star"])
        self.space["bin"].setText("Bin  (%d)" % counts["bin"])
        for key, b in self.space.items():
            b.setChecked(key == self.filter)
        self.lib.clear()
        for i, p in enumerate(self.photos):
            show = (self.filter == "all" and not p["bin"]) or (self.filter == "star" and p["star"] and not p["bin"]) \
                or (self.filter == "bin" and p["bin"])
            if show:
                it = QtWidgets.QListWidgetItem(icon_of(p["thumb"]), ("★ " if p["star"] else "") + os.path.basename(p["path"]))
                it.setData(QtCore.Qt.UserRole, i)
                self.lib.addItem(it)
        self.lib_title.setText({"all": "Photos", "star": "Collection", "bin": "Bin"}[self.filter] + "  (%d)" % self.lib.count())
        self.lib_hint.setVisible(self.lib.count() == 0)
        self.film.blockSignals(True)
        self.film.clear()
        for i, p in enumerate(self.photos):
            if not p["bin"]:
                it = QtWidgets.QListWidgetItem(icon_of(p["thumb"]), "")
                it.setData(QtCore.Qt.UserRole, i)
                it.setToolTip(os.path.basename(p["path"]))
                self.film.addItem(it)
                if i == self.cur:
                    self.film.setCurrentItem(it)
        self.film.blockSignals(False)

    def _selected_indices(self):
        lst = self.lib if self.stack.currentIndex() == 0 else self.film
        idx = [it.data(QtCore.Qt.UserRole) for it in lst.selectedItems()]
        return idx or ([self.cur] if self.cur >= 0 else [])

    def toggle_star(self):
        for i in self._selected_indices():
            self.photos[i]["star"] = not self.photos[i]["star"]
        self.refresh_lists()

    def toggle_bin(self):
        for i in self._selected_indices():
            self.photos[i]["bin"] = not self.photos[i]["bin"]
        if self.cur >= 0 and self.photos[self.cur]["bin"]:
            self.cur = -1
            self.viewer.clear()
            self.preview_rgb = None
        self.refresh_lists()

    def open_in_edit(self, i):
        self.select(i)
        self.show_page(1)

    def film_changed(self, cur, prev):
        if cur is not None:
            self.select(cur.data(QtCore.Qt.UserRole))

    def select(self, i):
        if i < 0 or i >= len(self.photos):
            return
        if self.cur >= 0 and self.cur != i and self.cur < len(self.photos):
            self.photos[self.cur]["flat"] = self.flat()
        if i == self.cur and self.preview_rgb is not None:
            return
        self.cur = i
        p = self.photos[i]
        self._loading = True
        self.apply_flat(p["flat"] or self.defaults)
        self._loading = False
        try:
            rgb, _ = core.load(p["path"])
        except Exception as e:
            self.statusBar().showMessage("Cannot open %s: %s" % (p["path"], e), 8000)
            return
        self.preview_rgb = core.down(rgb, PREVIEW)
        self.cache = {}
        self.viewer.set_images(qimg(self.preview_rgb), qimg(self.preview_rgb))
        self.viewer.fit()
        self.hist, self.hidx = [self.flat()], 0
        self.film.blockSignals(True)
        for r in range(self.film.count()):
            if self.film.item(r).data(QtCore.Qt.UserRole) == i:
                self.film.setCurrentRow(r)
        self.film.blockSignals(False)
        self.statusBar().showMessage(os.path.basename(p["path"]))
        self.request_preview()

    # ================================================================== preview / history
    def schedule(self, *_):
        if self._loading:
            return
        self.timer.start()
        self.hist_timer.start()

    def ref_lab(self):
        if not self.ref_path:
            return None
        if self._ref[0] != self.ref_path:
            rgb, _ = core.load(self.ref_path)
            self._ref = (self.ref_path, core.to_lab(core.down(rgb, 800)))
        return self._ref[1]

    def request_preview(self):
        if self.preview_rgb is None:
            return
        if self.worker is not None and self.worker.isRunning():
            self.pending = True
            return
        self.pending = False
        S = self.settings()
        self.viewer.busy = True
        self.viewer.update()
        self.worker = PreviewWorker(self.preview_rgb, self.ref_lab(), S, S["mode"], self.cache)
        self.worker.done.connect(self._preview_done)
        self.worker.start()

    def _preview_done(self, out, hist, ok):
        self.viewer.busy = False
        if ok:
            self.viewer.set_images(None, qimg(out))
            self.hist_w.set_data(hist)
        else:
            self.statusBar().showMessage("Preview: " + str(out), 8000)
        if self.pending:
            self.request_preview()
        else:
            self.viewer.update()

    def commit_history(self):
        f = self.flat()
        if self.hist and self.hist[self.hidx] == f:
            return
        self.hist = self.hist[:self.hidx + 1] + [f]
        self.hist = self.hist[-60:]
        self.hidx = len(self.hist) - 1

    def _goto(self, k):
        self.commit_history()
        if 0 <= k < len(self.hist):
            self.hidx = k
            self._loading = True
            self.apply_flat(self.hist[k])
            self._loading = False
            self.request_preview()

    def undo(self):
        self._goto(self.hidx - 1)

    def redo(self):
        self._goto(self.hidx + 1)

    def reset_all(self):
        self._loading = True
        self.apply_flat(self.defaults)
        self._loading = False
        self.schedule()

    def copy_settings(self):
        self.clip = self.flat()
        self.statusBar().showMessage("Settings copied", 3000)

    def paste_settings(self):
        if self.clip:
            self.apply_flat(self.clip)

    # ================================================================== presets / looks
    def user_presets(self):
        d = presets_dir()
        return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".json"))

    def refill_looks(self):
        self.looks_list.clear()
        for n in looks.LOOKS:
            self.looks_list.addItem(n)
        for n in self.user_presets():
            self.looks_list.addItem("Mine · " + n)

    def refill_assets(self):
        self.assets_list.clear()
        for n in looks.LOOKS:
            self.assets_list.addItem(n)
        for n in self.user_presets():
            self.assets_list.addItem("Mine · " + n)

    def apply_named(self, name):
        if name.startswith("Mine · "):
            p = os.path.join(presets_dir(), name[7:] + ".json")
            with open(p, encoding="utf-8") as f:
                self.apply_flat(json.load(f))
        else:
            self.apply_look(name)

    def save_preset_named(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save Preset", "Preset name:")
        if ok and name.strip():
            with open(os.path.join(presets_dir(), name.strip() + ".json"), "w", encoding="utf-8") as f:
                json.dump(self.flat(), f, indent=1)
            self.refill_looks()
            self.refill_assets()
            self.statusBar().showMessage("Preset saved: " + name.strip(), 4000)

    def delete_preset(self):
        it = self.assets_list.currentItem()
        if it and it.text().startswith("Mine · "):
            os.remove(os.path.join(presets_dir(), it.text()[7:] + ".json"))
            self.refill_looks()
            self.refill_assets()

    def sync_settings(self, all_photos=False):
        if self.cur < 0:
            return
        flat = self.flat()
        idx = [i for i, p in enumerate(self.photos) if not p["bin"]] if all_photos else None
        if idx is None:
            sel = [i for i in self._selected_indices() if i != self.cur]
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("Sync settings")
            box.setText("Copy the settings of this photo to:")
            b_sel = box.addButton("Selected photos (%d)" % len(sel), QtWidgets.QMessageBox.AcceptRole)
            b_all = box.addButton("All photos", QtWidgets.QMessageBox.AcceptRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.exec()
            c = box.clickedButton()
            if c is b_all:
                idx = [i for i, p in enumerate(self.photos) if not p["bin"]]
            elif c is b_sel:
                idx = sel
            else:
                return
        for i in idx:
            if i != self.cur:
                self.photos[i]["flat"] = dict(flat)
        self.statusBar().showMessage("Settings synced to %d photos" % max(0, len(idx) - (1 if self.cur in idx else 0)), 5000)

    # ================================================================== files / export
    def update_labels(self):
        self.lbl_ref.setText("Reference photo: " + (os.path.basename(self.ref_path) if self.ref_path else
                                                    "none (optional, used by AI Color Match and skin tone match)"))
        self.lbl_out.setText("Output folder: " + (self.out_dir or "not set"))

    def pick_ref(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Reference photo", "", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
        if p:
            self.set_ref(p)

    def set_ref(self, p):
        self.ref_path = p
        self.update_labels()
        self.cache = {}
        self.schedule()

    def pick_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.out_dir = d
            self.settings_store.setValue("out_dir", d)
            self.update_labels()

    def export_dialog(self):
        if not self.photos:
            QtWidgets.QMessageBox.information(self, "Export", "Add photos first (Create New).")
            return
        sel = [i for i in self._selected_indices() if not self.photos[i]["bin"]]
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Export")
        box.setText("Export to:\n%s" % (self.out_dir or "(choose a folder)"))
        b_sel = box.addButton("Selected (%d)" % len(sel), QtWidgets.QMessageBox.AcceptRole)
        b_all = box.addButton("All photos", QtWidgets.QMessageBox.AcceptRole)
        b_dir = box.addButton("Change folder...", QtWidgets.QMessageBox.ActionRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        c = box.clickedButton()
        if c is b_dir:
            self.pick_out()
            return self.export_dialog()
        if c is b_sel:
            self.start_export(sel)
        elif c is b_all:
            self.start_export([i for i, p in enumerate(self.photos) if not p["bin"]])

    def start_export(self, indices):
        indices = [i for i in indices if not self.photos[i]["bin"]]
        if not indices:
            return
        if not self.out_dir:
            self.pick_out()
            if not self.out_dir:
                return
        if self.cur >= 0:
            self.photos[self.cur]["flat"] = self.flat()
        jobs = [(self.photos[i]["path"], nest(self.photos[i]["flat"] or self.defaults)) for i in indices]
        self.pd = QtWidgets.QProgressDialog("Exporting...", "Cancel", 0, len(jobs), self)
        self.pd.setWindowModality(QtCore.Qt.WindowModal)
        self.pd.setMinimumDuration(0)
        self.exporter = ExportWorker(jobs, self.ref_lab(), self.out_dir)
        self.exporter.progress.connect(lambda n, t, name: (self.pd.setValue(n), self.pd.setLabelText("Exporting  " + name)))
        self.exporter.finished_all.connect(self._export_done)
        self.pd.canceled.connect(lambda: setattr(self.exporter, "cancel", True))
        self.exporter.start()

    def _export_done(self, errors):
        self.pd.close()
        msg = "Export finished.\n%s" % self.out_dir
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(errors[:8])
        QtWidgets.QMessageBox.information(self, "Export", msg)

    def do_lut(self):
        if self.cur < 0 or not self.ref_path:
            QtWidgets.QMessageBox.information(self, "LUT", "Open a photo and choose a reference photo first.")
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save LUT", "match.cube", "LUT (*.cube)")
        if not p:
            return
        M = self.settings()["match"]
        _, P = core.run_match(core.down(self.preview_rgb, 400), self.ref_lab(), M)
        core.export_cube(p, P, M)
        QtWidgets.QMessageBox.information(self, "LUT", "Colour match LUT saved.")

    def open_cull(self):
        d = os.path.dirname(self.photos[0]["path"]) if self.photos else None
        CullDialog(self, d).exec()

    def closeEvent(self, e):
        for t in (self.worker, self.exporter, getattr(self, 'warm', None)):
            if t is not None and t.isRunning():
                if t is self.exporter:
                    t.cancel = True
                t.wait(8000)
        super().closeEvent(e)
