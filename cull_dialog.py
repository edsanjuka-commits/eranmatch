import shutil
from PySide6 import QtWidgets, QtCore
import cull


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
