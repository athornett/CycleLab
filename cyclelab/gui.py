"""CycleLab PySide6 desktop interface.

Original implementation for CycleLab (MIT licence). Uses PySide6 (Qt for Python, LGPLv3)
as an unmodified, dynamically imported library.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget, QDialog, QTextBrowser)

from . import __label__, filters, fringes, ml, preprocess, sedrate, spectral

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(APP_DIR, "models")
DEFAULT_MODEL = os.path.join(MODEL_DIR, "default_model.pkl")


# ====================================================================== helpers
class PlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(8, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)

    def clear(self):
        self.fig.clear()
        return self.fig

    def draw(self):
        self.canvas.draw_idle()


class Worker(QThread):
    progress = Signal(int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def dspin(val, lo, hi, dec=4, step=None):
    s = QDoubleSpinBox()
    s.setDecimals(dec)
    s.setRange(lo, hi)
    s.setValue(val)
    if step:
        s.setSingleStep(step)
    s.setKeyboardTracking(False)
    return s


def ispin(val, lo, hi):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def combo(items):
    c = QComboBox()
    c.addItems(items)
    return c


def parse_pairs(text, default_weight=1.0):
    """Parse '405:1, 125:0.6' or one 'a, b' pair per line."""
    out = []
    for tok in text.replace(";", "\n").replace(",", "\n").split("\n") if ":" in text else text.splitlines():
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            a, b = tok.split(":", 1)
        elif "," in tok or "\t" in tok or " " in tok:
            parts = tok.replace("\t", " ").replace(",", " ").split()
            a, b = parts[0], parts[1]
        else:
            a, b = tok, default_weight
        out.append((float(a), float(b)))
    return out


def fill_table(table: QTableWidget, headers, rows):
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            txt = f"{v:.5g}" if isinstance(v, (float, np.floating)) else str(v)
            table.setItem(i, j, QTableWidgetItem(txt))
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)


def side_panel(*widgets):
    w = QWidget()
    lay = QVBoxLayout(w)
    for x in widgets:
        lay.addWidget(x)
    lay.addStretch(1)
    w.setMaximumWidth(360)
    return w


# ====================================================================== manual
MANUAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manual.html")
WORD_MANUAL = os.path.join(APP_DIR, "CycleLab_Manual_V0.2_251226.docx")
TAB_ANCHORS = {0: "data", 1: "spectrum", 2: "evolutive", 3: "filter", 4: "sedrate", 5: "fringes", 6: "nn"}


class ManualDialog(QDialog):
    """Non-modal viewer for the embedded HTML user manual, with search."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("CycleLab user manual")
        self.resize(900, 800)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        try:
            with open(MANUAL_PATH, encoding="utf-8") as fh:
                html = fh.read()
        except OSError:
            html = "<h1>Manual not found</h1><p>The file cyclelab/manual.html is missing.</p>"
        self.browser.setHtml(html.replace("CycleLab version shown in Help &gt; About.",
                                          f"This manual describes CycleLab {__label__}."))
        b_home = QPushButton("Contents")
        b_home.clicked.connect(lambda: self.goto(None))
        b_back = QPushButton("Back")
        b_back.clicked.connect(self.browser.backward)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the manual (Enter = next match)")
        self.search.returnPressed.connect(self.find_next)
        b_find = QPushButton("Find next")
        b_find.clicked.connect(self.find_next)
        self.status = QLabel("")
        top = QHBoxLayout()
        for wdg in (b_home, b_back, self.search, b_find, self.status):
            top.addWidget(wdg)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.browser)

    def goto(self, anchor):
        if anchor:
            self.browser.scrollToAnchor(anchor)
        else:
            self.browser.verticalScrollBar().setValue(0)

    def find_next(self):
        text = self.search.text().strip()
        if not text:
            return
        if self.browser.find(text):
            self.status.setText("")
            return
        # wrap around to the top
        cur = self.browser.textCursor()
        cur.movePosition(cur.MoveOperation.Start)
        self.browser.setTextCursor(cur)
        self.status.setText("" if self.browser.find(text) else "Not found")


# ====================================================================== main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"CycleLab {__label__} - periodic signal analysis - Andrew Thornett, Lichfield Radio Observatory")
        self.resize(1400, 900)
        self.df = None
        self.xc = self.yc = None  # cleaned raw (uneven allowed)
        self.x = self.y = None    # processed, evenly spaced
        self.dx = None
        self.trend = None
        self.img = None
        self.detector = None
        self._workers = []
        self.last_filtered = None

        self.tabs = QTabWidget()
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(2000)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.tabs)
        split.addWidget(self.log_box)
        split.setSizes([760, 140])
        self.setCentralWidget(split)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(250)
        self.statusBar().addPermanentWidget(self.progress)

        self._build_data_tab()
        self._build_spectrum_tab()
        self._build_evolutive_tab()
        self._build_filter_tab()
        self._build_sedrate_tab()
        self._build_fringe_tab()
        self._build_nn_tab()
        self._build_menu()

        if os.path.exists(DEFAULT_MODEL):
            try:
                self.detector = ml.CycleDetector.load(DEFAULT_MODEL)
                self.log("Loaded neural-network model from models/default_model.pkl")
            except Exception as e:  # noqa: BLE001
                self.log(f"Could not load default model: {e}")
        self._update_nn_status()
        self.log("Welcome to CycleLab. Load data (File > Open) or try a demo on the Data tab. Press F1 for the user manual.")

    # ------------------------------------------------------------------ utilities
    def log(self, msg):
        self.log_box.appendPlainText(msg)

    def units(self):
        return self.units_edit.text().strip() or "unit"

    def need_data(self):
        if self.y is None:
            QMessageBox.information(self, "No data", "Load or generate a data series first (Data tab).")
            return False
        return True

    def run_task(self, fn, on_done, label):
        w = Worker(fn)
        w.progress.connect(self.progress.setValue)
        w.done.connect(lambda r: (self.progress.setValue(100), self.log(f"{label}: finished."), on_done(r)))
        w.failed.connect(lambda m: (self.log(f"{label} FAILED: {m}"),
                                    QMessageBox.warning(self, "Error", m.splitlines()[0])))
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        self._workers.append(w)
        self.progress.setValue(0)
        self.log(f"{label}: running...")
        w.start()

    def safe(self, fn):
        def wrapped(*_):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                self.log(f"Error: {type(e).__name__}: {e}")
                QMessageBox.warning(self, "Error", f"{type(e).__name__}: {e}")
        return wrapped

    def save_csv(self, df: pd.DataFrame, default_name):
        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", default_name, "CSV (*.csv)")
        if path:
            df.to_csv(path, index=False)
            self.log(f"Saved {path}")

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        a = QAction("&Open data...", self)
        a.triggered.connect(self.safe(self.open_file))
        m.addAction(a)
        a = QAction("Open &interferogram image...", self)
        a.triggered.connect(self.safe(self.open_image))
        m.addAction(a)
        m.addSeparator()
        a = QAction("E&xit", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        h = self.menuBar().addMenu("&Help")
        a = QAction("&User manual", self)
        a.setShortcut(QKeySequence.HelpContents)  # F1
        a.triggered.connect(lambda: self.show_manual(TAB_ANCHORS.get(self.tabs.currentIndex())))
        h.addAction(a)
        a = QAction("Manual &contents", self)
        a.triggered.connect(lambda: self.show_manual(None))
        h.addAction(a)
        a = QAction("Manual as a &Word document", self)
        a.triggered.connect(self.open_word_manual)
        h.addAction(a)
        h.addSeparator()
        a = QAction("&About", self)
        a.triggered.connect(lambda: QMessageBox.about(
            self, "About CycleLab",
            f"<b>CycleLab {__label__}</b><br>Andrew Thornett, Lichfield Radio Observatory, astronomy.me.uk<br><br>Periodic-signal analysis for cyclostratigraphy, "
            "interferometry and other quasi-periodic data.<br><br>"
            "CycleLab is amateur-produced software and permanently a BETA: no version is ever declared final. It is supplied free of charge and 'as is', without guarantees of any kind, including any guarantee that its results are correct. The author accepts no liability for any loss or damage. Its security is not guaranteed. You use it at your own risk. Please report problems and wrong results to contact@astronomy.me.uk, with the version number.<br><br>"
            "Original code, MIT licence. Methods follow the published literature (see README).<br>"
            "Built with NumPy, SciPy, pandas, Matplotlib, scikit-learn (BSD) and "
            "PySide6 / Qt (LGPLv3). Films: LRO Film Maker V1.1 by Andrew Thornett, with Pillow (MIT-CMU), the voices of "
            "Windows, and FFmpeg (LGPL/GPL) if it is installed. See THIRD_PARTY_LICENSES.md."))
        h.addAction(a)

    def open_word_manual(self):
        if not (os.path.exists(WORD_MANUAL) and QDesktopServices.openUrl(QUrl.fromLocalFile(WORD_MANUAL))):
            QMessageBox.information(self, "Word manual", f"Could not open {WORD_MANUAL}. The same manual opens with F1.")

    def show_manual(self, anchor=None):
        if getattr(self, "_manual", None) is None:
            self._manual = ManualDialog(self)
        self._manual.goto(anchor)
        self._manual.show()
        self._manual.raise_()
        self._manual.activateWindow()

    # ================================================================== DATA TAB
    def _build_data_tab(self):
        self.plot_data = PlotPanel()
        b_open = QPushButton("Open data file...")
        b_open.clicked.connect(self.safe(self.open_file))
        b_demo = QPushButton("Demo: Milankovitch depth series")
        b_demo.clicked.connect(self.safe(self.demo_milankovitch))
        b_demo2 = QPushButton("Demo: noisy chirped fringe profile")
        b_demo2.clicked.connect(self.safe(self.demo_fringe_profile))

        self.xcol = QComboBox()
        self.ycol = QComboBox()
        self.units_edit = QLineEdit("m")
        self.dx_spin = dspin(0, 0, 1e9, 6)
        self.dx_spin.setSpecialValueText("auto (median)")
        self.detrend_combo = combo(["none", "mean", "linear", "poly", "lowess"])
        self.detrend_combo.setCurrentText("linear")
        self.detrend_param = dspin(0.3, 0, 50, 3, 0.05)
        self.std_check = QCheckBox("Standardise (zero mean, unit variance)")
        b_apply = QPushButton("Apply")
        b_apply.setDefault(True)
        b_apply.clicked.connect(self.safe(self.apply_processing))
        b_exp = QPushButton("Export processed series...")
        b_exp.clicked.connect(self.safe(lambda: self.need_data() and self.save_csv(
            pd.DataFrame({"x": self.x, "value": self.y, "trend": self.trend}), "processed.csv")))

        g = QGroupBox("Columns and processing")
        f = QFormLayout(g)
        f.addRow("x column (depth/time/px)", self.xcol)
        f.addRow("value column", self.ycol)
        f.addRow("x units", self.units_edit)
        f.addRow("Resample step dx", self.dx_spin)
        f.addRow("Detrend", self.detrend_combo)
        f.addRow("Param (poly degree / LOWESS span)", self.detrend_param)
        f.addRow(self.std_check)
        f.addRow(b_apply)
        self.data_info = QLabel("")
        self.data_info.setWordWrap(True)

        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(b_open, b_demo, b_demo2, g, b_exp, self.data_info))
        lay.addWidget(self.plot_data, 1)
        self.tabs.addTab(w, "1  Data")

    def _set_dataframe(self, df, xname=None, yname=None, units=None):
        self.df = df
        cols = list(df.columns)
        self.xcol.clear()
        self.xcol.addItems(["<row index>"] + cols)
        self.ycol.clear()
        self.ycol.addItems(cols)
        if xname:
            self.xcol.setCurrentText(xname)
        elif len(cols) >= 2:
            self.xcol.setCurrentText(cols[0])
        self.ycol.setCurrentText(yname or (cols[1] if len(cols) >= 2 else cols[0]))
        if units:
            self.units_edit.setText(units)
        self.apply_processing()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open data", "",
                                              "Data (*.csv *.txt *.dat *.tsv *.xlsx *.xls);;All (*)")
        if not path:
            return
        df = preprocess.load_table(path)
        self.log(f"Loaded {os.path.basename(path)}: {df.shape[0]} rows, columns {list(df.columns)}")
        self._set_dataframe(df)
        self.tabs.setCurrentIndex(0)

    def demo_milankovitch(self):
        d, v = preprocess.synthetic_milankovitch()
        self.log("Demo: 30 m section, sedimentation rate 2 cm/kyr, cycles 405/125/95/41/23/19 kyr + AR(1) noise. "
                 "Expected depth periods: 8.1, 2.5, 1.9, 0.82, 0.46, 0.38 m.")
        self._set_dataframe(pd.DataFrame({"depth_m": d, "proxy": v}), "depth_m", "proxy", "m")

    def demo_fringe_profile(self):
        rng = np.random.default_rng(2)
        x = np.arange(2000.0)
        per = 15 * (1 + 0.25 * x / 2000)
        ph = 2 * np.pi * np.cumsum(1 / per)
        y = 0.5 + 0.4 * (1 - 0.3 * x / 2000) * np.cos(ph) + 0.08 * rng.normal(size=x.size)
        self.log("Demo: fringe profile, period 15 -> 18.75 px (chirp), fading visibility, noise.")
        self._set_dataframe(pd.DataFrame({"pixel": x, "intensity": y}), "pixel", "intensity", "px")

    def apply_processing(self):
        if self.df is None:
            return
        yv = self.df[self.ycol.currentText()].to_numpy(float)
        if self.xcol.currentText() == "<row index>":
            xv = np.arange(len(yv), dtype=float)
        else:
            xv = self.df[self.xcol.currentText()].to_numpy(float)
        x, y = preprocess.clean(xv, yv)
        if len(x) < 16:
            raise ValueError("Fewer than 16 valid samples.")
        steps = np.diff(x)
        uneven = steps.std() > 1e-3 * steps.mean()
        xi, yi, dx = preprocess.interpolate_even(x, y, self.dx_spin.value() or None)
        method = self.detrend_combo.currentText()
        yd, tr = preprocess.detrend(xi, yi, method, self.detrend_param.value())
        if self.std_check.isChecked():
            yd = preprocess.standardize(yd)
        self.xc, self.yc = x, y - np.interp(x, xi, tr)
        self.x, self.y, self.dx, self.trend = xi, yd, dx, tr
        self.yi = yi  # interpolated, not detrended (raw intensity for fringe visibility)
        u = self.units()
        self.data_info.setText(
            f"{len(x)} samples, x = {x[0]:.4g} to {x[-1]:.4g} {u}\n"
            f"{'Uneven' if uneven else 'Even'} sampling; resampled dx = {dx:.4g} {u} ({len(xi)} points)\n"
            f"Nyquist period = {2 * dx:.4g} {u}; longest resolvable ~ {(xi[-1] - xi[0]) / 2:.4g} {u}")
        fig = self.plot_data.clear()
        a1, a2 = fig.subplots(2, 1, sharex=True)
        a1.plot(x, y, ".", ms=2, color="0.5", label="raw")
        a1.plot(xi, tr, "r-", lw=1.5, label=f"trend ({method})")
        a1.legend(loc="upper right")
        a1.set_ylabel("value")
        a2.plot(xi, yd, lw=0.8)
        a2.set_ylabel("processed")
        a2.set_xlabel(f"x ({u})")
        self.plot_data.draw()
        self.log(f"Processed: dx={dx:.4g} {u}, detrend={method}.")

    # ================================================================== SPECTRUM TAB
    def _build_spectrum_tab(self):
        self.plot_spec = PlotPanel()
        self.spec_method = combo(["MTM (multitaper)", "Periodogram (Hann)", "Lomb-Scargle (raw, uneven)"])
        self.spec_nw = dspin(2, 1, 6, 1, 0.5)
        self.spec_pad = ispin(4, 1, 32)
        self.spec_rn = combo(["robust AR(1) (Mann & Lees)", "classic AR(1)", "none"])
        self.spec_axis = combo(["period", "frequency"])
        self.spec_logy = QCheckBox("log power")
        self.spec_logy.setChecked(True)
        self.spec_level = combo(["0.9", "0.95", "0.99"])
        self.spec_level.setCurrentText("0.99")
        b = QPushButton("Compute spectrum")
        b.clicked.connect(self.safe(self.compute_spectrum))
        self.peak_table = QTableWidget()
        b_exp = QPushButton("Export spectrum...")
        b_exp.clicked.connect(self.safe(self.export_spectrum))
        g = QGroupBox("Spectrum")
        f = QFormLayout(g)
        f.addRow("Method", self.spec_method)
        f.addRow("Time-bandwidth NW", self.spec_nw)
        f.addRow("Zero-pad factor", self.spec_pad)
        f.addRow("Red noise", self.spec_rn)
        f.addRow("Peak table level", self.spec_level)
        f.addRow("x axis", self.spec_axis)
        f.addRow(self.spec_logy)
        f.addRow(b)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(g, QLabel("Peaks (merged within MTM bandwidth):"), self.peak_table, b_exp))
        lay.addWidget(self.plot_spec, 1)
        self.peak_table.setMinimumHeight(250)
        self.tabs.addTab(w, "2  Spectrum")
        self.spec = None

    def compute_spectrum(self):
        if not self.need_data():
            return
        m = self.spec_method.currentIndex()
        nw = self.spec_nw.value()
        n = len(self.y)
        if m == 0:
            sp = spectral.mtm(self.y, self.dx, nw=nw, pad=self.spec_pad.value())
            sep = 2 * nw / (n * self.dx)
        elif m == 1:
            sp = spectral.periodogram(self.y, self.dx, pad=self.spec_pad.value())
            sep = 1 / (n * self.dx)
        else:
            sp = spectral.lomb_scargle(self.xc, self.yc, oversample=self.spec_pad.value())
            sep = 1 / (n * self.dx)
        rn = self.spec_rn.currentIndex()
        if rn < 2:
            spectral.red_noise(sp, self.y, self.dx, "robust" if rn == 0 else "classic")
        self.spec = sp
        lvl = float(self.spec_level.currentText())
        peaks = spectral.find_peaks_above(sp, lvl if sp.conf else None, min_sep=sep)
        if not sp.conf:
            peaks = sorted(peaks, key=lambda d: -d["power"])[:20]
        peaks = sorted(peaks, key=lambda d: -d["period"])
        fill_table(self.peak_table, [f"Period ({self.units()})", "Freq", "Power/bkg"],
                   [(p["period"], p["freq"], p["ratio"]) for p in peaks])
        self._plot_spectrum(sp)
        msg = f"{sp.method}: {len(peaks)} peaks" + (f" above {lvl:.0%} AR(1) level (rho={sp.rho:.2f})"
                                                     if sp.conf else "")
        self.log(msg + ": " + ", ".join(f"{p['period']:.4g}" for p in peaks[:12]))

    def _plot_spectrum(self, sp, ax=None):
        own = ax is None
        if own:
            ax = self.plot_spec.clear().subplots()
        u = self.units()
        per = self.spec_axis.currentText() == "period"
        xv = sp.period if per else sp.freq
        ax.plot(xv, sp.power, "k-", lw=0.9, label=sp.method)
        if sp.background is not None:
            ax.plot(xv, sp.background, "b--", lw=1, label=f"AR(1) rho={sp.rho:.2f}")
            for (lv, c), col in zip(sp.conf.items(), ["g", "orange", "r"]):
                ax.plot(xv, c, color=col, lw=0.8, label=f"{lv:.0%}")
        if per:
            ax.set_xscale("log")
            ax.set_xlabel(f"Period ({u})")
            ax.invert_xaxis()
        else:
            ax.set_xlabel(f"Frequency (cycles/{u})")
        if self.spec_logy.isChecked():
            ax.set_yscale("log")
        ax.set_ylabel("Power")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        if own:
            self.plot_spec.draw()

    def export_spectrum(self):
        if self.spec is None:
            return
        sp = self.spec
        d = {"frequency": sp.freq, "period": sp.period, "power": sp.power}
        if sp.background is not None:
            d["ar1"] = sp.background
            for lv, c in sp.conf.items():
                d[f"conf_{int(lv * 100)}"] = c
        self.save_csv(pd.DataFrame(d), "spectrum.csv")

    # ================================================================== EVOLUTIVE TAB
    def _build_evolutive_tab(self):
        self.plot_evo = PlotPanel()
        self.evo_method = combo(["Sliding MTM", "Sliding periodogram", "Morlet wavelet"])
        self.evo_window = dspin(0, 0, 1e9, 4)
        self.evo_window.setSpecialValueText("auto (1/5 of record)")
        self.evo_step = dspin(0, 0, 1e9, 4)
        self.evo_step.setSpecialValueText("auto (window/10)")
        self.evo_norm = QCheckBox("Normalise each window")
        self.evo_norm.setChecked(True)
        self.evo_pmax = dspin(0, 0, 1e9, 4)
        self.evo_pmax.setSpecialValueText("auto")
        b = QPushButton("Compute")
        b.clicked.connect(self.safe(self.compute_evolutive))
        g = QGroupBox("Evolutive spectrum")
        f = QFormLayout(g)
        f.addRow("Method", self.evo_method)
        f.addRow("Window length (x units)", self.evo_window)
        f.addRow("Step (x units)", self.evo_step)
        f.addRow("Max period shown", self.evo_pmax)
        f.addRow(self.evo_norm)
        f.addRow(b)
        info = QLabel("Wavelet: Morlet (omega0 = 6), Torrence & Compo (1998). Shaded = cone of influence.")
        info.setWordWrap(True)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(g, info))
        lay.addWidget(self.plot_evo, 1)
        self.tabs.addTab(w, "3  Evolutive")

    def compute_evolutive(self):
        if not self.need_data():
            return
        u = self.units()
        fig = self.plot_evo.clear()
        a1, a2 = fig.subplots(2, 1, sharex=True, height_ratios=[1, 3])
        a1.plot(self.x, self.y, lw=0.7)
        a1.set_ylabel("value")
        span = self.x[-1] - self.x[0]
        pmax = self.evo_pmax.value() or None
        if self.evo_method.currentIndex() == 2:
            period, power, coi = spectral.morlet_cwt(self.y, self.dx)
            if pmax:
                k = period <= pmax
                period, power = period[k], power[k]
            m = a2.pcolormesh(self.x, period, np.log10(power + 1e-12), shading="auto", cmap="viridis")
            a2.fill_between(self.x, coi, period.max(), color="white", alpha=0.5, hatch="xx", lw=0)
            a2.set_ylim(period.min(), period.max())
            fig.colorbar(m, ax=a2, label="log10 power (normalised)")
        else:
            win = self.evo_window.value() or span / 5
            c, fq, P = spectral.evolutive(self.x, self.y, self.dx, win, self.evo_step.value() or None,
                                          "mtm" if self.evo_method.currentIndex() == 0 else "periodogram",
                                          pad=4, normalize=self.evo_norm.isChecked())
            period = 1 / fq
            k = period <= (pmax or win / 1.5)
            m = a2.pcolormesh(c, period[k], P[k], shading="auto", cmap="viridis")
            fig.colorbar(m, ax=a2, label="power" + (" (normalised)" if self.evo_norm.isChecked() else ""))
            self.log(f"Evolutive spectrum: window {win:.4g} {u}, {len(c)} windows.")
        a2.set_yscale("log")
        a2.set_ylabel(f"Period ({u})")
        a2.set_xlabel(f"x ({u})")
        self.plot_evo.draw()

    # ================================================================== FILTER TAB
    def _build_filter_tab(self):
        self.plot_filt = PlotPanel()
        self.filt_type = combo(["Gaussian", "Flat-top (Taner-type)"])
        self.filt_plo = dspin(0.7, 0, 1e9, 5)
        self.filt_phi = dspin(1.0, 0, 1e9, 5)
        self.filt_roll = dspin(0.25, 0.01, 5, 2, 0.05)
        b = QPushButton("Apply filter")
        b.clicked.connect(self.safe(self.apply_filter))
        b_from = QPushButton("Centre on strongest spectral peak (+/-15%)")
        b_from.clicked.connect(self.safe(self.filter_from_peak))
        b_exp = QPushButton("Export filter output...")
        b_exp.clicked.connect(self.safe(lambda: self.last_filtered is not None and self.save_csv(
            pd.DataFrame(self.last_filtered), "filtered.csv")))
        g = QGroupBox("Bandpass")
        f = QFormLayout(g)
        f.addRow("Type", self.filt_type)
        f.addRow("Shortest period", self.filt_plo)
        f.addRow("Longest period", self.filt_phi)
        f.addRow("Roll-off (flat-top only)", self.filt_roll)
        f.addRow(b_from)
        f.addRow(b)
        info = QLabel("Periods in x units. Gaussian: half amplitude at both limits. Output shows the "
                      "Hilbert amplitude envelope (e.g. eccentricity modulation of precession, fringe "
                      "visibility) and the instantaneous period.")
        info.setWordWrap(True)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(g, info, b_exp))
        lay.addWidget(self.plot_filt, 1)
        self.tabs.addTab(w, "4  Filter")

    def filter_from_peak(self):
        if not self.need_data():
            return
        sp = spectral.mtm(self.y, self.dx, pad=4)
        k = sp.freq > 3 / (len(self.y) * self.dx)
        p = 1 / sp.freq[k][np.argmax(sp.power[k])]
        self.filt_plo.setValue(p / 1.15)
        self.filt_phi.setValue(p * 1.15)
        self.apply_filter()

    def apply_filter(self):
        if not self.need_data():
            return
        plo, phi = sorted([self.filt_plo.value(), self.filt_phi.value()])
        if plo <= 0 or plo < 2 * self.dx:
            raise ValueError(f"Shortest period must exceed the Nyquist period {2 * self.dx:.4g}.")
        fl, fh = 1 / phi, 1 / plo
        if self.filt_type.currentIndex() == 0:
            yf = filters.gaussian_bandpass(self.y, self.dx, fl, fh)
        else:
            yf = filters.flattop_bandpass(self.y, self.dx, fl, fh, self.filt_roll.value())
        env, ph, fi = filters.demodulate(yf, self.dx)
        with np.errstate(divide="ignore"):
            ip = np.where(fi > 0, 1 / fi, np.nan)
        self.last_filtered = {"x": self.x, "value": self.y, "filtered": yf, "envelope": env,
                              "phase_rad": ph, "inst_period": ip}
        u = self.units()
        fig = self.plot_filt.clear()
        a1, a2, a3 = fig.subplots(3, 1, sharex=True, height_ratios=[2, 1, 1])
        a1.plot(self.x, self.y, color="0.6", lw=0.7, label="data")
        a1.plot(self.x, yf * (self.y.std() / (yf.std() or 1)), "C0", lw=1.2,
                label=f"filtered {plo:.4g}-{phi:.4g} {u} (scaled)")
        a1.legend(fontsize=8, loc="upper right")
        a2.plot(self.x, yf, "C0", lw=0.8)
        a2.plot(self.x, env, "r", lw=1.2, label="Hilbert envelope")
        a2.plot(self.x, -env, "r", lw=1.2)
        a2.legend(fontsize=8, loc="upper right")
        a3.plot(self.x, ip, "k", lw=0.8)
        lo, hi = np.nanpercentile(ip, [2, 98])
        a3.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        a3.set_ylabel(f"inst. period ({u})")
        a3.set_xlabel(f"x ({u})")
        self.plot_filt.draw()
        self.log(f"Filter {plo:.4g}-{phi:.4g} {u}: median instantaneous period {np.nanmedian(ip):.4g} {u}, "
                 f"{(ph[-1] - ph[0]) / (2 * np.pi):.1f} cycles counted.")

    # ================================================================== SED-RATE TAB
    def _build_sedrate_tab(self):
        self.plot_sed = PlotPanel()
        self.sed_target = QLineEdit(", ".join(f"{p:g}:{w:g}" for p, w in sedrate.DEFAULT_TARGET))
        self.sed_min = dspin(0.5, 0.001, 1e5, 3)
        self.sed_max = dspin(10, 0.001, 1e5, 3)
        self.sed_n = ispin(200, 20, 2000)
        self.sed_sim = ispin(200, 0, 5000)
        self.sed_nw = dspin(2, 1, 6, 1, 0.5)
        b = QPushButton("Run sedimentation-rate scan")
        b.clicked.connect(self.safe(self.run_sedrate))
        self.sed_win = dspin(0, 0, 1e9, 3)
        self.sed_win.setSpecialValueText("auto (1/3 of record)")
        b2 = QPushButton("Run evolutive scan")
        b2.clicked.connect(self.safe(self.run_evo_sedrate))
        g = QGroupBox("Target and search (x in metres)")
        f = QFormLayout(g)
        f.addRow("Target periods (kyr:weight)", self.sed_target)
        f.addRow("Min rate (cm/kyr)", self.sed_min)
        f.addRow("Max rate (cm/kyr)", self.sed_max)
        f.addRow("Number of rates", self.sed_n)
        f.addRow("AR(1) simulations", self.sed_sim)
        f.addRow("MTM NW", self.sed_nw)
        f.addRow(b)
        f.addRow("Sliding window (m)", self.sed_win)
        f.addRow(b2)

        self.sed_rate = dspin(2.0, 0.001, 1e5, 4)
        b3 = QPushButton("Convert depth -> time (constant rate)")
        b3.clicked.connect(self.safe(self.convert_constant))
        self.tie_edit = QPlainTextEdit()
        self.tie_edit.setPlaceholderText("Tie points, one per line: depth, age\n0, 0\n10, 500")
        self.tie_edit.setMaximumHeight(90)
        b4 = QPushButton("Convert depth -> time (tie points)")
        b4.clicked.connect(self.safe(self.convert_tiepoints))
        g2 = QGroupBox("Age model")
        f2 = QFormLayout(g2)
        f2.addRow("Rate (cm/kyr)", self.sed_rate)
        f2.addRow(b3)
        f2.addRow(self.tie_edit)
        f2.addRow(b4)
        info = QLabel("Correlates the data spectrum with the astronomical target over trial "
                      "sedimentation rates (COCO-style approach, Li et al. 2018; independent "
                      "implementation). p-values come from AR(1) surrogates. For deep time, adjust "
                      "obliquity/precession periods.")
        info.setWordWrap(True)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(g, g2, info))
        lay.addWidget(self.plot_sed, 1)
        self.tabs.addTab(w, "5  Sed. rate / tuning")

    def _target(self):
        pairs = parse_pairs(self.sed_target.text())
        if len(pairs) < 2:
            raise ValueError("Give at least two target periods.")
        return [p for p, _ in pairs], [w for _, w in pairs]

    def run_sedrate(self):
        if not self.need_data():
            return
        per, wt = self._target()
        y, dx = self.y.copy(), self.dx
        args = dict(periods=per, weights=wt, sr_min=self.sed_min.value(), sr_max=self.sed_max.value(),
                    n_rates=self.sed_n.value(), nw=self.sed_nw.value(), n_sim=self.sed_sim.value())

        def job(progress):
            return sedrate.sedrate_scan(y, dx, progress=progress, **args)

        def done(r):
            fig = self.plot_sed.clear()
            a1, a2, a3 = fig.subplots(3, 1, sharex=True)
            a1.plot(r["rates"], r["corr"], "k")
            a1.set_ylabel("correlation")
            a2.plot(r["rates"], r["p_value"], "r")
            a2.set_yscale("log")
            a2.axhline(0.01, ls="--", c="0.5")
            a2.axhline(0.05, ls=":", c="0.5")
            a2.set_ylabel("p (H0: AR(1) noise)")
            a3.plot(r["rates"], r["n_fitted"], "b")
            a3.set_ylabel("# target periods")
            a3.set_xscale("log")
            a3.set_xlabel("Sedimentation rate (cm/kyr)")
            i = int(np.nanargmax(r["corr"]))
            for a in (a1, a2, a3):
                a.axvline(r["rates"][i], c="g", lw=0.8)
            self.plot_sed.draw()
            self.sed_rate.setValue(round(float(r["rates"][i]), 4))
            self.log(f"Best correlation at {r['rates'][i]:.3g} cm/kyr (r={r['corr'][i]:.2f}, "
                     f"p={r['p_value'][i]:.3g}).")

        self.run_task(job, done, "Sed-rate scan")

    def run_evo_sedrate(self):
        if not self.need_data():
            return
        per, wt = self._target()
        win = self.sed_win.value() or (self.x[-1] - self.x[0]) / 3
        x, y, dx = self.x.copy(), self.y.copy(), self.dx
        smin, smax, nw = self.sed_min.value(), self.sed_max.value(), self.sed_nw.value()

        def job(progress):
            return sedrate.evolutive_sedrate(x, y, dx, win, None, per, wt, smin, smax, 120, nw)

        def done(r):
            c, rates, C = r
            fig = self.plot_sed.clear()
            ax = fig.subplots()
            m = ax.pcolormesh(c, rates, C, shading="auto", cmap="magma")
            ax.plot(c, rates[np.nanargmax(np.nan_to_num(C, nan=-9), axis=0)], "c.-", lw=0.8, label="max")
            ax.set_yscale("log")
            ax.set_xlabel(f"Depth ({self.units()})")
            ax.set_ylabel("Sedimentation rate (cm/kyr)")
            ax.legend()
            fig.colorbar(m, ax=ax, label="correlation")
            self.plot_sed.draw()

        self.run_task(job, done, f"Evolutive sed-rate scan (window {win:.3g})")

    def _clean_raw(self):
        yv = self.df[self.ycol.currentText()].to_numpy(float)
        xv = (np.arange(len(yv), dtype=float) if self.xcol.currentText() == "<row index>"
              else self.df[self.xcol.currentText()].to_numpy(float))
        return preprocess.clean(xv, yv)

    def convert_constant(self):
        if not self.need_data():
            return
        x, y = self._clean_raw()
        t = sedrate.depth_to_time_constant(x, self.sed_rate.value())
        self.log(f"Converted to time at {self.sed_rate.value():.4g} cm/kyr ({t[-1] - t[0]:.4g} kyr span).")
        self._set_dataframe(pd.DataFrame({"age_kyr": t, "value": y}), "age_kyr", "value", "kyr")
        self.tabs.setCurrentIndex(0)

    def convert_tiepoints(self):
        if not self.need_data():
            return
        pairs = parse_pairs(self.tie_edit.toPlainText())
        x, y = self._clean_raw()
        t = sedrate.depth_to_time_tiepoints(x, [p for p, _ in pairs], [a for _, a in pairs])
        if np.any(np.diff(t) <= 0):
            raise ValueError("Tie points give non-increasing ages.")
        self.log(f"Converted to time using {len(pairs)} tie points.")
        self._set_dataframe(pd.DataFrame({"age_kyr": t, "value": y}), "age_kyr", "value", "kyr")
        self.tabs.setCurrentIndex(0)

    # ================================================================== FRINGE TAB
    def _build_fringe_tab(self):
        self.plot_fr = PlotPanel()
        b_img = QPushButton("Open interferogram image...")
        b_img.clicked.connect(self.safe(self.open_image))
        b_demo = QPushButton("Demo interferogram")
        b_demo.clicked.connect(self.safe(self.demo_image))
        self.fr_source = combo(["Image profile", "Current 1D data series"])
        self.fr_axis = combo(["Profile along x (fringes vertical)", "Profile along y (fringes horizontal)"])
        self.fr_start = ispin(0, 0, 100000)
        self.fr_stop = ispin(0, 0, 100000)
        self.fr_stop.setSpecialValueText("end")
        self.fr_lambda = dspin(632.8, 0.001, 1e7, 3)
        self.fr_double = QCheckBox("Double pass (surface height = OPD/2)")
        self.fr_bw = dspin(0.6, 0.1, 1.5, 2, 0.05)
        b1 = QPushButton("Analyse 1D profile")
        b1.clicked.connect(self.safe(self.analyse_1d))
        b2 = QPushButton("Analyse 2D phase map (image)")
        b2.clicked.connect(self.safe(self.analyse_2d))
        g = QGroupBox("Fringe analysis (Fourier-transform method)")
        f = QFormLayout(g)
        f.addRow("Source", self.fr_source)
        f.addRow("Direction", self.fr_axis)
        f.addRow("Average band from", self.fr_start)
        f.addRow("to", self.fr_stop)
        f.addRow("Wavelength (nm)", self.fr_lambda)
        f.addRow(self.fr_double)
        f.addRow("Filter width (x carrier)", self.fr_bw)
        f.addRow(b1)
        f.addRow(b2)
        self.fr_info = QLabel("")
        self.fr_info.setWordWrap(True)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(b_img, b_demo, g, self.fr_info))
        lay.addWidget(self.plot_fr, 1)
        self.tabs.addTab(w, "6  Fringes")

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open interferogram", "",
                                              "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All (*)")
        if not path:
            return
        self.img = fringes.load_image_gray(path)
        self.log(f"Loaded image {os.path.basename(path)} {self.img.shape[1]}x{self.img.shape[0]} px")
        self._show_image()
        self.tabs.setCurrentIndex(5)

    def demo_image(self):
        self.img, _ = fringes.synthetic_fringes(bump=1.5, noise=0.05)
        self.log("Demo interferogram: tilted carrier (14 px, 10 deg) with a 1.5-wave Gaussian bump.")
        self._show_image()

    def _show_image(self):
        fig = self.plot_fr.clear()
        ax = fig.subplots()
        ax.imshow(self.img, cmap="gray")
        ax.set_title("Interferogram")
        self.plot_fr.draw()

    def analyse_1d(self):
        lam = self.fr_lambda.value()
        if self.fr_source.currentIndex() == 0:
            if self.img is None:
                raise ValueError("Load an image or use the demo interferogram first.")
            axis = 1 if self.fr_axis.currentIndex() == 0 else 0
            stop = self.fr_stop.value() or None
            prof = fringes.profile(self.img, axis, self.fr_start.value(), stop)
            dx, u = 1.0, "px"
        else:
            if not self.need_data():
                return
            prof, dx, u = self.yi, self.dx, self.units()
        r = fringes.takeda_1d(prof, dx, bw_frac=self.fr_bw.value())
        xx = np.arange(len(prof)) * dx
        total = np.unwrap(r["wrapped"])
        nfr = (total.max() - total.min()) / (2 * np.pi)
        opd = fringes.phase_to_opd(r["phase"], lam, self.fr_double.isChecked())
        fig = self.plot_fr.clear()
        axs = fig.subplots(2, 2)
        if self.fr_source.currentIndex() == 0:
            axs[0, 0].imshow(self.img, cmap="gray")
            s, e = self.fr_start.value(), self.fr_stop.value() or (self.img.shape[0 if axis == 1 else 1])
            if axis == 1:
                axs[0, 0].add_patch(Rectangle((0, s), self.img.shape[1], e - s, fill=False, ec="r"))
            else:
                axs[0, 0].add_patch(Rectangle((s, 0), e - s, self.img.shape[0], fill=False, ec="r"))
            axs[0, 0].set_title("band averaged")
        else:
            axs[0, 0].axis("off")
        axs[0, 1].plot(xx, prof, "k", lw=0.7)
        axs[0, 1].plot(xx, prof.mean() + r["amplitude"], "r", lw=1)
        axs[0, 1].set_title("profile and envelope")
        axs[1, 0].plot(xx, opd, "b")
        axs[1, 0].set_ylabel(("height" if self.fr_double.isChecked() else "OPD") + " (nm)")
        axs[1, 0].set_title("phase (carrier removed)")
        axs[1, 1].plot(xx, r["visibility"], "g")
        axs[1, 1].set_title("fringe visibility")
        for a in (axs[0, 1], axs[1, 0], axs[1, 1]):
            a.set_xlabel(u)
        self.plot_fr.draw()
        txt = (f"Carrier period {1 / r['carrier']:.4g} {u}; {nfr:.1f} fringes across profile.\n"
               f"Phase deviation range {np.ptp(r['phase']) / (2 * np.pi):.3f} waves = {np.ptp(opd):.4g} nm.\n"
               f"Median visibility {np.median(r['visibility']):.3f}.")
        self.fr_info.setText(txt)
        self.log(txt.replace("\n", " "))

    def analyse_2d(self):
        if self.img is None:
            raise ValueError("Load an image or use the demo interferogram first.")
        r = fringes.takeda_2d(self.img, bw_frac=self.fr_bw.value() + 0.2)
        opd = fringes.phase_to_opd(r["phase"], self.fr_lambda.value(), self.fr_double.isChecked())
        fig = self.plot_fr.clear()
        axs = fig.subplots(1, 3)
        axs[0].imshow(self.img, cmap="gray")
        axs[0].set_title("interferogram")
        axs[1].imshow(r["wrapped"], cmap="twilight")
        axs[1].set_title("wrapped phase")
        m = axs[2].imshow(opd, cmap="RdBu_r")
        axs[2].set_title(("height" if self.fr_double.isChecked() else "OPD") + " map (tilt removed)")
        fig.colorbar(m, ax=axs[2], label="nm", shrink=0.7)
        self.plot_fr.draw()
        cy, cx = r["carrier"]
        txt = (f"2D carrier: period {1 / np.hypot(cx, cy):.3g} px at {np.degrees(np.arctan2(cy, cx)):.1f} deg. "
               f"Peak-to-valley {np.ptp(opd):.4g} nm, RMS {opd.std():.4g} nm.")
        self.fr_info.setText(txt)
        self.log(txt)

    # ================================================================== NEURAL NET TAB
    def _build_nn_tab(self):
        self.plot_nn = PlotPanel()
        self.nn_status = QLabel()
        self.nn_status.setWordWrap(True)
        self.nn_nsyn = ispin(4000, 200, 100000)
        self.nn_epochs = ispin(60, 5, 2000)
        b_train = QPushButton("Train base model (synthetic)")
        b_train.clicked.connect(self.safe(self.nn_train_base))
        self.nn_thr = dspin(0.5, 0.05, 0.99, 2, 0.05)
        b_pred = QPushButton("Detect cycles in current data")
        b_pred.clicked.connect(self.safe(self.nn_predict))
        self.nn_table = QTableWidget()
        self.nn_table.setMinimumHeight(150)
        self.nn_known = QLineEdit()
        self.nn_known.setPlaceholderText("known periods, e.g. 8.1, 2.5, 0.82")
        b_add = QPushButton("Add current series as training example")
        b_add.clicked.connect(self.safe(self.nn_add_example))
        self.nn_ft_epochs = ispin(30, 5, 1000)
        b_ft = QPushButton("Fine-tune on my examples")
        b_ft.clicked.connect(self.safe(self.nn_finetune))
        b_save = QPushButton("Save model...")
        b_save.clicked.connect(self.safe(self.nn_save))
        b_load = QPushButton("Load model...")
        b_load.clicked.connect(self.safe(self.nn_load))

        g1 = QGroupBox("1. Pre-train")
        f1 = QFormLayout(g1)
        f1.addRow("Synthetic signals", self.nn_nsyn)
        f1.addRow("Epochs", self.nn_epochs)
        f1.addRow(b_train)
        g2 = QGroupBox("2. Detect")
        f2 = QFormLayout(g2)
        f2.addRow("Probability threshold", self.nn_thr)
        f2.addRow(b_pred)
        g3 = QGroupBox("3. Learn from your data")
        f3 = QFormLayout(g3)
        f3.addRow(self.nn_known)
        f3.addRow(b_add)
        f3.addRow("Epochs", self.nn_ft_epochs)
        f3.addRow(b_ft)
        hb = QWidget()
        hl = QHBoxLayout(hb)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(b_save)
        hl.addWidget(b_load)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(side_panel(self.nn_status, g1, g2, self.nn_table, g3, hb))
        lay.addWidget(self.plot_nn, 1)
        self.tabs.addTab(w, "7  Neural network")

    def _update_nn_status(self):
        d = self.detector
        if d is None or not d.trained:
            s = "No trained model. Click 'Train base model' (about 1 minute)."
        else:
            s = (f"Model ready. {len(d.examples)} of your examples stored.\n"
                 f"History: " + "; ".join(d.history[-3:]))
        self.nn_status.setText(s)

    def nn_train_base(self):
        n, ep = self.nn_nsyn.value(), self.nn_epochs.value()

        def job(progress):
            det = ml.CycleDetector()
            sc = det.train_base(n_samples=n, epochs=ep, progress=progress)
            return det, sc

        def done(r):
            det, sc = r
            if self.detector is not None:
                det.examples = self.detector.examples
            self.detector = det
            os.makedirs(MODEL_DIR, exist_ok=True)
            det.save(DEFAULT_MODEL)
            self.log(f"Base model trained (precision {sc['precision']:.2f}, recall {sc['recall']:.2f} per "
                     "frequency bin on synthetic data). Saved to models/default_model.pkl")
            self._update_nn_status()

        self.run_task(job, done, "Neural-network training")

    def nn_predict(self):
        if not self.need_data():
            return
        if self.detector is None or not self.detector.trained:
            raise RuntimeError("Train or load a model first.")
        per, prob, det = self.detector.predict(self.y, self.dx, self.nn_thr.value())
        u = self.units()
        fill_table(self.nn_table, [f"Period ({u})", "Probability"],
                   [(d["period"], d["probability"]) for d in sorted(det, key=lambda d: -d["period"])])
        sp = spectral.red_noise(spectral.mtm(self.y, self.dx, pad=4), self.y, self.dx, "robust")
        fig = self.plot_nn.clear()
        a1, a2 = fig.subplots(2, 1, sharex=True)
        a1.plot(sp.period, sp.power, "k", lw=0.8, label="MTM")
        a1.plot(sp.period, sp.conf[0.95], "orange", lw=0.8, label="95% AR(1)")
        a1.set_yscale("log")
        a1.legend(fontsize=8)
        a2.plot(per, prob, "C0.-", lw=1)
        a2.axhline(self.nn_thr.value(), ls="--", c="0.5")
        for d in det:
            a1.axvline(d["period"], c="C3", lw=0.8, alpha=0.6)
            a2.axvline(d["period"], c="C3", lw=0.8, alpha=0.6)
        a2.set_ylabel("NN probability of a cycle")
        a2.set_ylim(0, 1)
        a2.set_xscale("log")
        a2.set_xlim(per.max(), per.min())
        lim = (2 * self.dx, (self.x[-1] - self.x[0]) / 2)
        a2.set_xlim(lim[1], lim[0])
        a2.set_xlabel(f"Period ({u})")
        self.plot_nn.draw()
        self.log("NN detected periods: " + (", ".join(f"{d['period']:.4g} ({d['probability']:.2f})"
                                                       for d in det) or "none"))

    def nn_add_example(self):
        if not self.need_data():
            return
        txt = self.nn_known.text().replace(";", ",")
        periods = [float(t) for t in txt.split(",") if t.strip()]
        if self.detector is None:
            self.detector = ml.CycleDetector()
        self.detector.add_example(self.y, self.dx, periods)
        self.log(f"Added training example ({len(self.y)} samples, periods {periods}).")
        self._update_nn_status()

    def nn_finetune(self):
        if self.detector is None or not self.detector.examples:
            raise RuntimeError("Add at least one example with known periods first.")
        det, ep = self.detector, self.nn_ft_epochs.value()

        def job(progress):
            det.fine_tune(epochs=ep, progress=progress)
            return det

        def done(d):
            os.makedirs(MODEL_DIR, exist_ok=True)
            d.save(DEFAULT_MODEL)
            self._update_nn_status()
            self.log("Fine-tuned model saved to models/default_model.pkl")

        self.run_task(job, done, "Neural-network fine-tuning")

    def nn_save(self):
        if self.detector is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save model", "cyclelab_model.pkl", "Model (*.pkl)")
        if path:
            self.detector.save(path)
            self.log(f"Model saved to {path}")

    def nn_load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load model", MODEL_DIR, "Model (*.pkl)")
        if not path:
            return
        if QMessageBox.question(self, "Load model",
                                "Model files can contain executable code. Only load files you created "
                                "or trust. Continue?") != QMessageBox.Yes:
            return
        self.detector = ml.CycleDetector.load(path)
        self._update_nn_status()
        self.log(f"Loaded model {path}")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("CycleLab")
    win = MainWindow()
    win.show()
    try:  # the button "Make a film..."; the program works without it too
        from . import film_pack, lro_film
        lro_film.attach(win, film_pack)
    except Exception as e:  # noqa: BLE001
        win.log(f"The film maker is not available: {e}")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
