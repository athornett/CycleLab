# -*- coding: utf-8 -*-
# LRO Film Maker - Copyright (C) 2026 Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk).
# Licence: GNU GPL-3.0-or-later or GNU AGPL-3.0-or-later, whichever the program that contains this file uses.
"""LRO Film Maker V1.1 (251226): makes narrated films inside a program: (1) a tour of the program, (2) the results of the
data that is loaded, (3) both together. The user chooses the length. Two synthesised voices, one female and one male.

A program supplies a "film pack" (the words, pictures and measurements); this file does the rest: the window, the
fitting of the words to the chosen length, the voices, the captions, the moving pictures (2D, 3D, and 3D with time or
colour as the fourth quantity) and the film file. The film is made in a second process: the program stays usable.
Needs numpy and Pillow. The voices are those of Windows (offline); espeak-ng or macOS 'say' elsewhere; without any
voice the film has captions only. ffmpeg writes the .mp4; without it Windows' own encoder is used.

Permanent BETA, amateur-produced: no guarantees, no liability, use at your own risk. Problems: contact@astronomy.me.uk"""
import json, math, os, pickle, re, shutil, struct, subprocess, sys, tempfile, threading, time, traceback, wave
import numpy as np

VERSION, DATE = 'V1.1', '251226'
LENGTHS = (2, 5, 10, 15)                                   # minutes offered in the window
KINDS = (('tour', 'Tour of the program'), ('results', 'Results from the data that is loaded'), ('both', 'Both: the tour, then the results'))
W0, H0, FPS = 1920, 1080, 25
BOX = (40, 116, 1880, 912)                                 # the picture area, in units of a 1920 x 1080 picture
BW, BH = BOX[2] - BOX[0], BOX[3] - BOX[1]
BG, PANEL, INK, ACC, DIM, GRID = (8, 22, 51), (16, 38, 82), (232, 236, 246), (255, 207, 90), (150, 170, 205), (39, 64, 111)
COL = [(127, 208, 255), (255, 207, 90), (123, 224, 160), (255, 138, 92), (192, 139, 255), (255, 127, 174)]
WHO = {'f': (255, 150, 185), 'm': (120, 190, 255)}
BADGES = {'REAL': ('REAL DATA', (46, 160, 90)), 'DATA': ('LOADED DATA', (46, 160, 90)), 'SIM': ('SIMULATED DATA', (150, 90, 200)),
          'ILL': ('ILLUSTRATION', (226, 120, 40)), 'PROG': ('THE PROGRAM', (60, 120, 200))}


class NoData(Exception):
    """raised by a pack's results function when there is nothing loaded to talk about; the text tells the user what to do"""


# ============================================================================================ what a pack is made of
def scene(title, badge, show, say, rank=1):
    """One scene. badge: ('REAL'|'DATA'|'SIM'|'ILL'|'PROG', small text). show: the picture at its start. say: a list of
    (depth, words[, picture]): depth 1 is in every film, 2 from about 5 minutes, 3 only in long films; a picture given
    with a line appears when that line is spoken. Words that start with '+' need the line before them.
    rank: scenes with a higher rank are left out first when the film is short."""
    return dict(title=title, badge=badge, show=show, say=[tuple(x) for x in say], rank=rank)


def _a(x): return None if x is None else np.asarray(x, dtype=float)
def Shot(img, focus=None, caption='', mark=None):
    """a picture (RGB array, PIL image or file name). focus: (x0, y0, x1, y1) as fractions, the part the camera moves to.
    mark: (x0, y0, x1, y1) as fractions, a frame drawn round something."""
    return dict(kind='shot', img=_rgb(img), focus=focus, caption=caption, mark=mark)
def Live(tab=None, widget=None, focus=None, caption='', mark=None, do=None):
    """a picture of the program's own window, taken when the film is made. tab: name of a tab ('Main/Sub' for tabs in tabs),
    widget: a function(window) that returns the widget to show, do: a function(window) called before the picture is taken
    (it may return a function that puts everything back)."""
    return dict(kind='live', tab=tab, widget=widget, focus=focus, caption=caption, mark=mark, do=do)
def Line(x, ys, xlabel='', ylabel='', caption='', marks=(), logx=False, logy=False, dots=False, xfmt=None, fill=False, band=None, yrange=None, vlines=()):
    """curves that draw themselves. ys: one curve, or a list of (values, name). marks: [(x, y, 'text')]. band: (low, high) curves.
    xfmt: None, 'date', 'time' or 'datetime' (x = seconds since 1970, UTC). vlines: [(x, 'text')]"""
    if not (isinstance(ys, (list, tuple)) and len(ys) and isinstance(ys[0], tuple)): ys = [(ys, '')]
    return dict(kind='line', x=_a(x), ys=[(_a(y), n) for y, n in ys], xlabel=xlabel, ylabel=ylabel, caption=caption, marks=[tuple(m) for m in marks], logx=logx,
                logy=logy, dots=dots, xfmt=xfmt, fill=fill, band=None if band is None else (_a(band[0]), _a(band[1])), yrange=yrange, vlines=[tuple(v) for v in vlines])
def Heat(Z, xr=(0, 1), yr=(0, 1), xlabel='', ylabel='', zlabel='', caption='', cmap='turbo', lim=None, xfmt=None, yfmt=None, down=True):
    """a map: Z[row, column], columns along x, rows along y. down: row 0 (yr[0]) is at the top, as in a waterfall"""
    return dict(kind='heat', Z=_shrink(Z, 1400, 700), xr=tuple(xr), yr=tuple(yr), xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, caption=caption, cmap=cmap, lim=lim, xfmt=xfmt, yfmt=yfmt, down=down)
def Surface(Z, xr=(0, 1), yr=(0, 1), xlabel='', ylabel='', zlabel='', C=None, clabel='', caption='', cmap='turbo', lim=None, zlim=None, spin=(-60, 10), el=32, xfmt=None, yfmt=None, how='mean'):
    """a turning 3D landscape: height Z, colour C (the fourth quantity; default the height). how: 'mean' or 'max' when Z is made smaller"""
    return dict(kind='surface', Z=_shrink(Z, 66, 46, how), C=None if C is None else _shrink(C, 66, 46, how), xr=tuple(xr), yr=tuple(yr), xlabel=xlabel, ylabel=ylabel, zlabel=zlabel,
                clabel=clabel, caption=caption, cmap=cmap, lim=lim, zlim=zlim, spin=spin, el=el, xfmt=xfmt, yfmt=yfmt)
def Cloud(x, y, z, c=None, t=None, tlabels=None, xlabel='', ylabel='', zlabel='', clabel='', caption='', cmap='turbo', lim=None, size=5, spin=(-60, 60), el=24, joined=False, equal=False, star=None, xfmt=None, yfmt=None, nmax=3500):
    """turning 3D points; colour c is the fourth quantity. t: the points appear in this order (time), tlabels: [(value of t, 'text')]
    shown as a clock. joined: draw them as a line. equal: same scale on the three axes. star: [(x, y, z, 'name')] fixed labels."""
    x, y, z = _a(x), _a(y), _a(z); k = np.isfinite(x) & np.isfinite(y) & np.isfinite(z); ix = np.flatnonzero(k)
    if len(ix) > nmax: ix = ix[np.linspace(0, len(ix) - 1, nmax).astype(int)] if joined or t is not None else np.sort(np.random.default_rng(1).choice(ix, nmax, replace=False))
    g = lambda q: None if q is None else _a(q)[ix]
    return dict(kind='cloud', x=x[ix], y=y[ix], z=z[ix], c=g(c), t=g(t), tlabels=tlabels, xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, clabel=clabel, caption=caption, cmap=cmap, lim=lim, size=size,
                spin=spin, el=el, joined=joined, equal=equal, star=star, xfmt=xfmt, yfmt=yfmt)
def Bars(names, values, err=None, ylabel='', caption='', series=None, fmt=None, hline=None):
    """bars that grow. values: one list, or a list of lists with series=[names]. hline: (value, 'text')"""
    v = np.atleast_2d(np.asarray(values, float)); return dict(kind='bars', names=[str(n) for n in names], v=v, err=None if err is None else np.atleast_2d(np.asarray(err, float)), ylabel=ylabel, caption=caption, series=series, fmt=fmt, hline=hline)
def Facts(items, caption=''):
    """big numbers: [('1,420 MHz', 'where hydrogen radiates')], 1 to 6 of them"""
    return dict(kind='facts', items=[(str(a), str(b)) for a, b in items], caption=caption)
def Cards(items, caption=''):
    """panels: [('Heading', ['line', 'line'])], 1 to 4 of them"""
    return dict(kind='cards', items=[(str(a), [str(q) for q in b]) for a, b in items], caption=caption)
def Art(name, caption='', **data):
    """a moving drawing from the pack: the function art_<name>(L, c, u, t, d) draws on canvas c; u runs 0..1, t in seconds, d = data"""
    return dict(kind='art', name=name, caption=caption, data=data)


def _rgb(img):
    from PIL import Image
    if isinstance(img, str): img = Image.open(img)
    if hasattr(img, 'convert'): img = np.asarray(img.convert('RGB'))
    a = np.asarray(img)
    if a.dtype != np.uint8: a = (np.clip(a, 0, 1)*255).astype(np.uint8) if a.dtype.kind == 'f' else a.astype(np.uint8)
    if a.ndim == 2: a = np.repeat(a[:, :, None], 3, 2)
    return a[:, :, :3].copy()
def _shrink(Z, nx, ny, how='mean'):
    """a smaller grid; each new cell is the mean (or maximum) of the old ones; gaps stay gaps"""
    Z = np.asarray(Z, float); Z = np.where(np.isfinite(Z), Z, np.nan)
    if Z.ndim != 2 or not Z.size: raise ValueError('a map needs a 2D table of numbers')
    import warnings
    for ax, n in ((0, ny), (1, nx)):
        m = Z.shape[ax]
        if m > n:
            e = np.linspace(0, m, n + 1).astype(int); f = np.nanmax if how == 'max' else np.nanmean
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); Z = np.stack([f(np.take(Z, range(a, b), ax), axis=ax) for a, b in zip(e, e[1:])], ax)
    return Z


# ============================================================================================ measuring, and saying numbers
def num(x, sig=3):
    """a number as it should be read: 11063 -> 11,100; 0.0423 -> 0.0423; 5.00 -> 5"""
    try: x = float(x)
    except Exception: return str(x)
    if not math.isfinite(x): return 'unknown'
    if x == 0: return '0'
    d = sig - 1 - int(math.floor(math.log10(abs(x)))); y = round(x, d)
    if abs(y) >= 1e15 or abs(y) < 1e-5:
        m, e = ('%.*e' % (sig - 1, x)).split('e'); return '%s times 10 to the %s%d' % (m.rstrip('0').rstrip('.') if '.' in m else m, 'minus ' if int(e) < 0 else '', abs(int(e)))
    s = '{:,.{p}f}'.format(y, p=max(0, d)).replace('-', '−'); return s.rstrip('0').rstrip('.') if '.' in s else s
def count(n, one, many=None):
    """count(1, 'spectrum', 'spectra') -> '1 spectrum'; whole numbers are given exactly"""
    n = int(round(n)); return '%s %s' % ('{:,}'.format(n), one if n == 1 else (many or one + 's'))
def share(a, b):
    """a out of b, in words: 'about 1 in 4', 'nearly all' ..."""
    f = a/float(b) if b else 0.
    for lo, hi, w in ((0, 0, 'none'), (0, .02, 'very few'), (.98, 1, 'nearly all')):
        if (lo < f <= hi) or (lo == hi == f): return 'all' if f == 1 else w
    return '%s%%' % num(100*f, 2)
def span(seconds):
    """a length of time in words: '3 hours', '2.5 minutes'"""
    s = abs(float(seconds))
    for lim, q, w in ((90, 1, 'second'), (5400, 60, 'minute'), (172800, 3600, 'hour'), (86400*700, 86400, 'day'), (1e99, 86400*365.25, 'year')):
        if s < lim: n = num(s/q, 2); return '%s %s' % (n, w if n == '1' else w + 's')
def day(ts, year=True):
    """seconds since 1970 (UTC) -> '3 October 2024'"""
    q = time.gmtime(float(ts)); return '%d %s' % (q.tm_mday, time.strftime('%B %Y' if year else '%B', q))
def clock(ts): return time.strftime('%H:%M', time.gmtime(float(ts)))
def peak(x, y, low=False):
    """(x, y, index) of the highest (or lowest) point; None if there is none"""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel(); k = np.isfinite(x) & np.isfinite(y)
    if not k.any(): return None
    q = np.where(k, y, np.inf if low else -np.inf); i = int(np.argmin(q) if low else np.argmax(q)); return x[i], y[i], i
def trend(x, y):
    """straight-line fit: dict(slope, err, t, r, n). t above about 3 (either sign) is more than chance for independent points"""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel(); k = np.isfinite(x) & np.isfinite(y); x, y = x[k], y[k]; n = len(x)
    if n < 4 or np.ptp(x) == 0: return None
    X, Y = x - x.mean(), y - y.mean(); b = (X*Y).sum()/(X*X).sum(); r = Y - b*X; e = math.sqrt(max((r*r).sum()/(n - 2)/(X*X).sum(), 0))
    c = (X*Y).sum()/math.sqrt(max((X*X).sum()*(Y*Y).sum(), 1e-300)); return dict(slope=b, err=e, t=b/e if e else float('inf'), r=c, n=n, a=y.mean() - b*x.mean())
def width(x, y, base=None):
    """full width at half height round the highest point; None when it is not enclosed"""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel(); b = np.nanmedian(y) if base is None else base; p = peak(x, y)
    if p is None: return None
    h = b + (p[1] - b)/2; i = j = p[2]
    while i > 0 and y[i] > h: i -= 1
    while j < len(y) - 1 and y[j] > h: j += 1
    return abs(x[j] - x[i]) if y[i] <= h and y[j] <= h else None


# ============================================================================================ looking into the program
def _qt():
    for q in ('PyQt5', 'PyQt6', 'PySide6', 'PySide2'):
        if q + '.QtWidgets' in sys.modules:
            import importlib
            return [importlib.import_module(q + '.' + m) for m in ('QtCore', 'QtGui', 'QtWidgets')]
    return None
def is_tk(w): return hasattr(w, 'winfo_toplevel') and hasattr(w, 'tk')
def children(w, kind=None):
    """all widgets inside w (Qt or Tk); kind: a class name such as 'QTabWidget' or 'Notebook'"""
    if is_tk(w):
        out, todo = [], [w]
        while todo:
            q = todo.pop(0)
            for c in q.winfo_children(): out.append(c); todo.append(c)
    else: out = w.findChildren(_qt()[2].QWidget)
    return [c for c in out if kind is None or kind in [k.__name__ for k in type(c).__mro__]]
def figures(w):
    """matplotlib figures shown in the window, in order: [(figure, canvas widget)]"""
    out = []
    if is_tk(w):
        import gc
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg as T
            top = str(w.winfo_toplevel()); names = [str(c) for c in children(w)]
            for o in gc.get_objects():
                try:
                    if isinstance(o, T) and str(o.get_tk_widget()) in names: out.append((o.figure, o.get_tk_widget()))
                except Exception: pass
            out.sort(key=lambda q: names.index(str(q[1])))
        except Exception: pass
        return out
    return [(c.figure, c) for c in children(w) if hasattr(c, 'figure') and hasattr(c, 'draw_idle')]
def fig_shot(fig, focus=None, caption='', mark=None, dpi=130):
    """a matplotlib figure as a sharp picture"""
    import io
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=dpi, facecolor=fig.get_facecolor()); b.seek(0); from PIL import Image
    return Shot(Image.open(b), focus, caption, mark)
def curves(ax):
    """the curves in a matplotlib axes: [(x, y, name)], only those with more than 3 finite points"""
    out = []
    for l in ax.get_lines():
        try: x, y = np.asarray(l.get_xdata(orig=False), float), np.asarray(l.get_ydata(orig=False), float)
        except Exception: continue
        if len(x) == len(y) and (np.isfinite(x) & np.isfinite(y)).sum() > 3: n = str(l.get_label()); out.append((x, y, '' if n.startswith('_') else n))
    return out
def maps(ax):
    """the pictures and colour meshes in a matplotlib axes: [(Z, (x0, x1), (y0, y1))], row 0 at y0"""
    out = []
    for im in ax.get_images():
        Z = np.ma.filled(np.ma.asarray(im.get_array()).astype(float), np.nan)
        if Z.ndim == 2 and min(Z.shape) > 2: e = im.get_extent(); y = (e[2], e[3]) if im.origin == 'lower' else (e[3], e[2]); out.append((Z, (e[0], e[1]), y))
    for q in ax.collections:
        c = getattr(q, '_coordinates', None)
        if c is not None and q.get_array() is not None:
            Z = np.ma.filled(np.ma.asarray(q.get_array()).astype(float), np.nan)
            if Z.ndim == 1:
                for d in (1, 0):
                    if Z.size == (c.shape[0] - d)*(c.shape[1] - d): Z = Z.reshape(c.shape[0] - d, c.shape[1] - d); break
            if Z.ndim == 2 and min(Z.shape) > 2: out.append((Z, (c[0, 0, 0], c[0, -1, 0]), (c[0, 0, 1], c[-1, 0, 1])))
    return out
def _tabs(w):
    """[(tab widget, index, text)]"""
    out = []
    if is_tk(w):
        for n in children(w, 'Notebook'): out += [(n, i, str(n.tab(t, 'text')).strip()) for i, t in enumerate(n.tabs())]
    else:
        for n in ([w] if hasattr(w, 'tabText') else []) + children(w, 'QTabWidget'): out += [(n, i, str(n.tabText(i)).replace('&', '').strip()) for i in range(n.count())]
    return out
def tab_names(w): return [t for _, _, t in _tabs(w)]
def _pump(w, n=4):
    for _ in range(n):
        if is_tk(w): w.update_idletasks(); w.update()
        else: Q = _qt(); Q[2].QApplication.processEvents(Q[0].QEventLoop.AllEvents, 40)          # with a limit: displays that never rest would keep it for ever
        time.sleep(.02)
def open_tab(w, name):
    """shows a tab (exact name, else a name that starts with or contains it); returns a function that goes back, or None if there is no such tab"""
    back = []; here = w
    for part in name.split('/'):
        L = _tabs(here); p = part.strip().lower(); m = [q for q in L if q[2].lower() == p] or [q for q in L if q[2].lower().startswith(p)] or [q for q in L if p in q[2].lower()]
        if not m: [b() for b in reversed(back)]; return None
        n, i, _ = m[0]
        if is_tk(w): old = n.select(); n.select(i); back.append(lambda n=n, old=old: n.select(old)); here = n.nametowidget(n.tabs()[i])
        else: old = n.currentIndex(); n.setCurrentIndex(i); back.append(lambda n=n, old=old: n.setCurrentIndex(old)); here = n.widget(i)
        _pump(w)
    return lambda: [b() for b in reversed(back)]
def grab(w):
    """a picture of a widget or window as an RGB array"""
    for f, c in figures(w):
        try:
            if (c.winfo_ismapped() if is_tk(w) else c.isVisible()): (f.canvas if is_tk(w) else c).draw()
        except Exception: pass
    _pump(w)
    if is_tk(w): return _grab_tk(w)
    G = _qt()[1]; im = w.grab().toImage(); F = getattr(G.QImage, 'Format_RGB888', None) or G.QImage.Format.Format_RGB888; im = im.convertToFormat(F)
    p = im.constBits(); n = im.bytesPerLine()*im.height()
    if hasattr(p, 'setsize'): p.setsize(n)
    return np.frombuffer(bytes(p), np.uint8)[:n].reshape(im.height(), im.bytesPerLine())[:, :im.width()*3].reshape(im.height(), im.width(), 3).copy()
def _grab_tk(w):
    from PIL import Image
    try:
        import ctypes; from ctypes import wintypes as T
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        for f, a in ((u.GetWindowRect, (T.HWND, ctypes.c_void_p)), (u.GetWindowDC, (T.HWND,)), (u.ReleaseDC, (T.HWND, T.HDC)), (u.PrintWindow, (T.HWND, T.HDC, T.UINT)), (g.CreateCompatibleDC, (T.HDC,)),
                     (g.CreateCompatibleBitmap, (T.HDC, ctypes.c_int, ctypes.c_int)), (g.SelectObject, (T.HDC, T.HANDLE)), (g.GetDIBits, (T.HDC, T.HANDLE, T.UINT, T.UINT, ctypes.c_void_p, ctypes.c_void_p, T.UINT)),
                     (g.DeleteObject, (T.HANDLE,)), (g.DeleteDC, (T.HDC,))): f.argtypes = a
        for f in (u.GetWindowDC, g.CreateCompatibleDC, g.CreateCompatibleBitmap, g.SelectObject): f.restype = T.HANDLE
        h = int(w.winfo_toplevel().wm_frame(), 16); r = T.RECT(); u.GetWindowRect(h, ctypes.byref(r)); W, H = r.right - r.left, r.bottom - r.top
        dc = u.GetWindowDC(h); m = g.CreateCompatibleDC(dc); b = g.CreateCompatibleBitmap(dc, W, H); old = g.SelectObject(m, b); ok = u.PrintWindow(h, m, 2)
        hd = struct.pack('<IiiHHIIiiII', 40, W, -H, 1, 32, 0, 0, 0, 0, 0, 0); buf = ctypes.create_string_buffer(W*H*4); g.SelectObject(m, old); g.GetDIBits(m, b, 0, H, buf, ctypes.create_string_buffer(hd, 44), 0)
        g.DeleteObject(b); g.DeleteDC(m); u.ReleaseDC(h, dc); a = np.frombuffer(buf.raw, np.uint8).reshape(H, W, 4)[:, :, 2::-1]
        x, y = w.winfo_rootx() - r.left, w.winfo_rooty() - r.top; a = a[max(0, y):y + w.winfo_height(), max(0, x):x + w.winfo_width()]
        if ok and a.size and a.std() > 1: return a.copy()
    except Exception: pass
    from PIL import ImageGrab
    w.winfo_toplevel().lift(); _pump(w); x, y = w.winfo_rootx(), w.winfo_rooty(); return np.asarray(ImageGrab.grab((x, y, x + w.winfo_width(), y + w.winfo_height())).convert('RGB')).copy()
def _roomy(win, w=1280, h=800):
    """makes a small window large enough for good pictures; returns the function that puts it back"""
    try:
        if is_tk(win):
            t = win.winfo_toplevel(); a, b = t.winfo_width(), t.winfo_height(); g = t.geometry(); W, H = min(max(a, w), t.winfo_screenwidth() - 40), min(max(b, h), t.winfo_screenheight() - 90)
            if t.state() != 'normal' or (W <= a and H <= b): return lambda: None
            t.geometry('%dx%d' % (W, H)); _pump(win, 12); return lambda: t.geometry(g)
        t = win.window(); q = _qt()[2].QApplication.primaryScreen().availableGeometry(); a, b = t.width(), t.height(); W, H = min(max(a, w), q.width() - 20), min(max(b, h), q.height() - 50)
        if t.isMaximized() or t.isFullScreen() or (W <= a and H <= b): return lambda: None
        t.resize(W, H); _pump(win, 12); return lambda: t.resize(a, b)
    except Exception: return lambda: None
def _settle(win):
    """a running flowgraph needs a moment to fill a tab that has just been opened"""
    if hasattr(win, 'start') and hasattr(win, 'wait') and hasattr(win, 'connect') and not is_tk(win):
        t = time.time()
        while time.time() - t < 1.2: _pump(win, 2)
def _resolve(v, win, log):
    """Live pictures are taken here, in the program's own window; everything else passes through"""
    if v is None or v['kind'] != 'live': return v
    back = undo = None
    try:
        if v['do']: undo = v['do'](win); _pump(win)
        if v['tab']:
            back = open_tab(win, v['tab'])
            if back is None: log('no tab called %r' % v['tab'])
            else: _settle(win)
        w = v['widget'](win) if v['widget'] else win; return Shot(grab(w if w is not None else win), v['focus'], v['caption'], v['mark'])
    except Exception as e: log('picture of the window: %s' % e); return None
    finally:
        for f in (back, undo):
            try:
                if callable(f): f()
            except Exception: pass


# ============================================================================================ the words
_L = r'(?<![A-Za-z])'
_UNITS = [(r'g/kg\b', 'grams per kilogram'), (r'mm/h\b', 'millimetres per hour'), (r'%/hPa\b', 'per cent per hectopascal'), (r'counts/min\b', 'counts per minute'), (r'km(?:2|²)(?!\w)', 'square kilometres'), (r'm²(?!\w)', 'square metres'), (r'kPa\b', 'kilopascals'), (r'mA\b', 'milliamps'), (r'(?:µ|μ)T\b', 'microtesla'), (r'kV\b', 'kilovolts'), (r'V\b', 'volts'),
          (r'km/s\b', 'kilometres per second'), (r'm/s\b', 'metres per second'), (r'mph\b', 'miles per hour'), (r'km/h\b', 'kilometres per hour'), (r'(?:µ|μ)m\b', 'micrometres'), (r'g/cm(?:2|²)', 'grams per square centimetre'), (r'W/m(?:2|²)', 'watts per square metre'),
          (r'(?:/|per )cm(?:3|³)', 'per cubic centimetre'), (r'GHz\b', 'gigahertz'), (r'MHz\b', 'megahertz'), (r'kHz\b', 'kilohertz'), (r'Hz\b', 'hertz'), (r'dBm\b', 'dBm'), (r'dBi\b', 'dBi'), (r'dB\b', 'decibels'),
          (r'°C\b', ' degrees Celsius'), (r'°', ' degrees'), (r'kpc\b', 'kiloparsecs'), (r'hPa\b', 'hectopascals'), (r'nT\b', 'nanotesla'), (r'(?:µ|μ)s\b', 'microseconds'), (r'ms\b', 'milliseconds'), (r'ns\b', 'nanoseconds'),
          (r'(?:µ|μ)V\b', 'microvolts'), (r'mV\b', 'millivolts'), (r'nm\b', 'nanometres'), (r'mm\b', 'millimetres'), (r'cm\b', 'centimetres'), (r'km\b', 'kilometres'), (r'MeV\b', 'mega electron volts'), (r'GeV\b', 'giga electron volts'), (r'kyr\b', 'thousand years')]
_LETTERS = 'FFT FFTs SDR SDRs RDS VNA VNAs SWR VSWR LSR UTC GRC CSV RFI VLF ELF USB DAB DRM WFM NFM GPS FWHM RMS SNR AGC ADC HF VHF UHF AM FM CW LO ML AI PC UK USA US CPU GUI NVIS MPX QRSS PNG'.split()
_IPA = [(r"\bEinstein's\b", 'ˈaɪnstaɪnz'), (r'\bEinstein\b', 'ˈaɪnstaɪn'), (r'\bSIDs\b', 'sɪdz'), (r'\bSID\b', 'sɪd'), (r'\bPtarmigan\b', 'ˈtɑːmɪɡən'), (r'\bPerseids\b', 'ˈpɜːsiːɪdz'), (r'\bdipoles\b', 'ˈdaɪpəʊlz'),
  (r'\b[Mm]egahertz\b', 'ˈmɛɡəhɜːts'), (r'\b[Kk]ilohertz\b', 'ˈkɪləʊhɜːts'), (r'\bGNU\b', 'ɡnuː'), (r'\b[Ff]lowgraph\b', 'ˈfləʊɡɹɑːf'), (r'\b[Ff]lowgraphs\b', 'ˈfləʊɡɹɑːfs'), (r'\b[Mm]uon\b', 'ˈmjuːɒn'), (r'\b[Mm]uons\b', 'ˈmjuːɒnz'),
  (r'\bPicoMuon\b', 'ˈpiːkəʊmjuːɒn'), (r'\bPico\b', 'ˈpiːkəʊ'), (r'\bUKRAA\b', 'ˌjuː.keɪ.ɑːɹ.eɪ.ˈeɪ'), (r'\b[Pp]ions\b', 'ˈpaɪɒnz'), (r'\b[Dd]ipole\b', 'ˈdaɪpəʊl'), (r'\b[Uu]sed\b(?! to (?:be|have)\b)', 'juːzd'), (r'\b[Ll]earned\b', 'lɜːnd'),
  (r'\b[Rr]ow\b', 'ɹəʊ'), (r'\b[Uu]ses\b', 'ˈjuːzɪz'), (r'\b[Ii]nterferometry\b', 'ˌɪntəfəˈɹɒmɪtɹɪ'), (r'\b[Rr]eflectometry\b', 'ˌɹiːflɛkˈtɒmɪtɹɪ'), (r'\b[Rr]adiometer\b', 'ˌɹeɪdɪˈɒmɪtə'), (r'\b[Mm]agnetometer\b', 'ˌmæɡnɪˈtɒmɪtə'),
  (r'\b[Pp]eriodogram\b', 'ˌpɪəɹɪˈɒdəɡɹæm'), (r'\b[Hh]ectopascals\b', 'ˈhɛktəʊpæskəlz'), (r'\b[Hh]ectopascal\b', 'ˈhɛktəʊpæskəl'), (r'\b[Mm]illiseconds\b', 'ˈmɪlɪsɛkəndz'), (r'\b[Mm]icroseconds\b', 'ˈmaɪkɹəʊsɛkəndz'), (r'\b[Nn]anometres\b', 'ˈnænəʊmiːtəz'),
  (r'\b[Kk]iloparsecs\b', 'ˈkɪləʊpɑːsɛks'), (r'\b[Kk]iloparsec\b', 'ˈkɪləʊpɑːsɛk'), (r'\b[Pp]arsecs\b', 'ˈpɑːsɛks'), (r'\bFourier\b', 'ˈfʊɹɪeɪ'), (r'\bPoisson\b', 'ˈpwɑːsɒn'), (r'\bLandau\b', 'ˈlændaʊ'), (r'\bGumbel\b', 'ˈɡʌmbəl'), (r'\bDicke\b', 'ˈdɪkɪ'),
  (r'\bNançay\b', 'ˈnɒnseɪ'), (r'\bCassiopeia\b', 'ˌkæsɪəˈpiːə'), (r'\bSagittarius\b', 'ˌsædʒɪˈtɛəɹɪəs'), (r'\bStellarium\b', 'stɛˈlɛəɹɪəm'), (r'\b[Aa]stropy\b', 'ˈæstɹəʊpaɪ'), (r'\bPyTorch\b', 'ˈpaɪtɔːtʃ'), (r"\bNOAA's\b", 'ˈnəʊəz'), (r"\bNOAA\b(?!')", 'ˈnəʊə'),
  (r'\bSuperSID\b', 'ˈsuːpəsɪd'), (r'\b[Gg]eostationary\b', 'ˌdʒiːəʊˈsteɪʃənɹɪ'), (r'\b[Ll]aboratory\b', 'ləˈbɒɹətɹɪ'), (r'\b[Pp]lugin\b', 'ˈplʌɡɪn'), (r'\b[Pp]assband\b', 'ˈpɑːsbænd'), (r'\b[Bb]andpass\b', 'ˈbændpɑːs'), (r'\b[Dd]emodulate\b', 'diːˈmɒdjʊleɪt'),
  (r'\b[Rr]ecombine\b', 'ˌɹiːkəmˈbaɪn'), (r'\b[Rr]ecombination\b', 'ˌɹiːkɒmbɪˈneɪʃən'), (r'\b[Mm]asers\b', 'ˈmeɪzəz'), (r'\bH ?I\b', 'ˌeɪtʃˈwʌn'), (r'\bIF\b', 'aɪˈɛf'), (r'\bezRA\b', 'ˌiːzɪɑːɹˈeɪ'), (r"\bezCon\b(?!')", 'ˈiːzɪkɒn'), (r'\bezCol\b', 'ˈiːzɪkɒl'),
  (r'\bezSky\b', 'ˈiːzɪskaɪ'), (r'\bezGal\b', 'ˈiːzɪɡæl'), (r'\bezGLon\b', 'ˌiːzɪdʒiːˈlɒn'), (r'\bezPlot\b', 'ˈiːzɪplɒt'), (r'\bezFix\b', 'ˈiːzɪfɪks'), (r'\bezFilm\b', 'ˈiːzɪfɪlm'), (r'\bSun(?=\.)', 'sʌn'), (r'\b[Vv]ersion\b', 'ˈvɜːʃən'),
  (r'\b(?<!first )(?<!the )(?<!The )(?<!of )(?<!in )(?<!no )(?<!its )[Uu]se\b', 'juːz'), (r'\bseparate\b(?! (?:nearby|gas|them|close|the))', 'ˈsɛpɹət'), (r'\b[Ss]urvey\b', 'ˈsɜːveɪ'), (r'\b[Ss]urveys\b', 'ˈsɜːveɪz'), (r'\b[Ss]egments\b', 'ˈsɛɡmənts'),
  (r'\b[Cc]ontrast\b', 'ˈkɒntɹɑːst'), (r'\b[Cc]onvert\b', 'kənˈvɜːt'), (r'\b[Aa]pproximate\b', 'əˈpɹɒksɪmət'), (r'\b[Pp]ixels\b', 'ˈpɪk.səlz'), (r'\b[Pp]ixel\b', 'ˈpɪk.səl'), (r'\b[Rr]eanalysis\b', 'ˌɹiː.ə.ˈnæl.ə.sɪs'), (r'\b[Uu]nderstood\b', 'ˌʌn.də.ˈstʊd'),
  (r'\b[Dd]eclination\b', 'ˌdɛk.lɪ.ˈneɪ.ʃən'), (r'\b[Aa]bsent\b', 'ˈæb.sənt'), (r'\b[Ww]avelengths\b', 'ˈweɪv.lɛŋθs'), (r'\b[Ww]avelength\b', 'ˈweɪv.lɛŋθ'), (r'\b[Ss]idebands\b', 'ˈsaɪd.bændz'), (r'\b[Ss]ideband\b', 'ˈsaɪd.bænd'),
  (r'\b[Nn]arrowband\b', 'ˈnæ.ɹəʊ.bænd'), (r'\b[Oo]utliers\b', 'ˈaʊt.laɪ.əz'), (r'\b[Ss]teerable\b', 'ˈstɪə.ɹə.bəl'), (r'\bforty\b', 'ˈfɔːtiː'),
  (r'\blives\b(?= (?:in|up|on|near|at|for|only|there|among)\b)', 'lɪvz'), (r'\bclose\b(?= to\b| together\b| by\b|,|\.)', 'kləʊs')]
def spoken(text):
    """caption text -> the words for the voice (plain text)"""
    s = text.replace('−', '-').replace('±', ' plus or minus ').replace('×', ' times ').replace('·', ' ').replace('≈', ' about ').replace('σ', ' sigma').replace('λ', 'lambda').replace('’', "'")
    s = re.sub(r'(?<=\d)\s*[–]\s*(?=\d)', ' to ', s); s = re.sub(r'(^|[\s(])-(?=\d)', r'\1minus ', s); s = re.sub(r'\bV(\d+\.\d+)\b', r'version \1', s)
    for a, b in _UNITS: s = re.sub((r'(?<=\d)\s?' if a[0] != '(' or a.startswith('(?:µ') else r'\s?') + a, ' ' + b, s) if not a.startswith('°') else re.sub(r'\s?' + a, b, s)
    s = re.sub(r'(?<=\d) K\b(?!\w)', ' kelvin', s)
    s = re.sub(r'\b1 (kilometre|metre|megahertz|kilohertz|hertz|gigahertz|decibel|degree|microsecond|millisecond|nanosecond|kiloparsec|hectopascal|millimetre|centimetre|nanometre)s\b', r'1 \1', s)
    for q in _LETTERS: s = re.sub(r'\b%s\b' % q, ' '.join(q) if not q.endswith('s') else ' '.join(q[:-1]) + 's', s)
    s = re.sub(r'\bIQ\b', 'I Q', s); s = re.sub(r'\b4(\d),(\d{3})\b', lambda m: 'forty %s thousand%s' % ('' if m.group(1) == '0' else m.group(1), '' if m.group(2) == '000' else (' and ' if m.group(2)[0] == '0' else ' ') + str(int(m.group(2)))), s)
    return re.sub(r'\s+', ' ', s).strip()
def ssml(text, rate):
    from xml.sax.saxutils import escape
    x = escape(spoken(text))
    for a, p in _IPA: x = re.sub(a, lambda m, p=p: "<phoneme alphabet='ipa' ph='%s'>%s</phoneme>" % (p, m.group(0)), x) if '<' not in x else ''.join(q if q.startswith('<') else re.sub(a, lambda m, p=p: "<phoneme alphabet='ipa' ph='%s'>%s</phoneme>" % (p, m.group(0)), q) for q in re.split(r'(<phoneme.*?</phoneme>)', x))
    return "<prosody rate='%s'>%s</prosody>" % (rate, x)
def sentences(t): return [q.strip() for q in re.split(r'(?<=[.?!])\s+(?=[A-Z0-9"\'‘“(])', t.strip()) if q.strip()]
def seconds(text):
    """how long the words take, before they are spoken"""
    s = spoken(text); return .32*len(sentences(text)) + sum(len(w) + 1 + 6*sum(c.isdigit() for c in w)*.6 for w in s.split())/14.6

PAUSE_SCENE, PAUSE_TURN, PAUSE_LINE, LEAD, TAIL = 1.25, .55, .30, 1.8, 3.2
def _cost(sc, js, dur=seconds): return PAUSE_SCENE + sum(dur(sc['say'][j][1].lstrip('+')) + .25 for j in js) if js else 0.
def choose(scenes, target, dur=seconds):
    """which lines fit into 'target' seconds: depth 1 of every scene first, then depth 2, then 3; scenes keep their order. -> [[line numbers]]"""
    pick = [set() for _ in scenes]; tot = LEAD + TAIL
    first = lambda s, j: 0 if s.get('must') and s['say'][j][0] == 1 else 1            # the shortest opening and closing are always there
    units = sorted((first(s, j), s['say'][j][0], s['rank'], i, j) for i, s in enumerate(scenes) for j in range(len(s['say'])))
    for must, d, r, i, j in units:
        s = scenes[i]
        if s['say'][j][1].startswith('+') and (j - 1) not in pick[i]: continue
        new = pick[i] | {j}; extra = _cost(s, new, dur) - _cost(s, pick[i], dur)
        if not must or target is None or tot + extra <= target: pick[i] = new; tot += extra
    return [sorted(p) for p in pick], tot


# ============================================================================================ the voices
_PS = r"""param([string]$Dir)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $k = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $k.Wait() | Out-Null; $k.Result }
$syn = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$all = @([Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices)
function Pick([string]$gender, [string[]]$names) {
  foreach ($n in $names) { $v = $all | Where-Object { $_.DisplayName -eq $n } | Select-Object -First 1; if ($v) { return $v } }
  foreach ($l in 'en-GB*', 'en-IE*', 'en-AU*', 'en*', '*') { $v = $all | Where-Object { "$($_.Gender)" -eq $gender -and $_.Language -like $l } | Select-Object -First 1; if ($v) { return $v } }
  return $syn.Voice }
$voice = @{ f = (Pick 'Female' @('Microsoft Hazel', 'Microsoft Susan')); m = (Pick 'Male' @('Microsoft George', 'Microsoft Ryan')) }
[IO.File]::WriteAllText((Join-Path $Dir 'voices.txt'), $voice.f.DisplayName + '|' + $voice.m.DisplayName)
$items = Get-Content -Raw -Encoding UTF8 (Join-Path $Dir 'say.json') | ConvertFrom-Json
foreach ($i in $items) {
  $syn.Voice = $voice[$i.who]; $s = $i.ssml; if ($syn.Voice.Language -notlike 'en*') { $s = $s -replace '</?phoneme[^>]*>', '' }
  $x = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='$($syn.Voice.Language)'>" + $s + '</speak>'
  $st = Await ($syn.SynthesizeSsmlToStreamAsync($x)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]); $n = [uint32]$st.Size
  $rd = New-Object Windows.Storage.Streams.DataReader($st.GetInputStreamAt(0)); Await ($rd.LoadAsync($n)) ([uint32]) | Out-Null
  $b = New-Object byte[] $n; $rd.ReadBytes($b); [IO.File]::WriteAllBytes((Join-Path $Dir ($i.id + '.wav')), $b); $rd.Dispose(); $st.Dispose()
  [Console]::Out.WriteLine('said'); [Console]::Out.Flush() }
"""
RATE = {'f': '-1%', 'm': '-6%'}
_NOWIN = dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) if os.name == 'nt' else {}
def speak(items, work, tick=lambda k, n: None):
    """items: [(id, 'f'|'m', words)] -> work/<id>.wav for each. Returns the names of the two voices, or None when there is no voice"""
    todo = [q for q in items if not os.path.isfile(os.path.join(work, q[0] + '.wav'))]
    if not todo: return tuple(open(os.path.join(work, 'voices.txt'), encoding='utf-8-sig').read().split('|'))
    if os.name == 'nt':
        json.dump([dict(id=a, who=b, ssml=ssml(c, RATE[b])) for a, b, c in todo], open(os.path.join(work, 'say.json'), 'w', encoding='utf-8')); f = os.path.join(work, 'say.ps1'); open(f, 'w', encoding='utf-8-sig').write(_PS)
        ps = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'); k = 0
        p = subprocess.Popen([ps, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', f, '-Dir', work], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=open(os.path.join(work, 'say.err'), 'w'), text=True, **_NOWIN)
        for l in p.stdout: k += 1; tick(k, len(todo))
        if p.wait() == 0 and all(os.path.isfile(os.path.join(work, q[0] + '.wav')) for q in todo): return tuple(open(os.path.join(work, 'voices.txt'), encoding='utf-8-sig').read().split('|'))
        print('voices: ' + open(os.path.join(work, 'say.err'), errors='replace').read()[-600:]); return None
    es, mac = shutil.which('espeak-ng') or shutil.which('espeak'), shutil.which('say') if sys.platform == 'darwin' else None
    if not (es or mac): return None
    for k, (a, b, c) in enumerate(todo):
        f = os.path.join(work, a + '.wav')
        cmd = [mac, '-v', 'Kate' if b == 'f' else 'Daniel', '--data-format=LEI16@22050', '-o', f, spoken(c)] if mac else [es, '-v', 'en-gb+f3' if b == 'f' else 'en-gb+m3', '-s', '150', '-w', f, spoken(c)]
        if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode: return None
        tick(k + 1, len(todo))
    names = ('Kate', 'Daniel') if mac else ('espeak female', 'espeak male'); open(os.path.join(work, 'voices.txt'), 'w').write('|'.join(names)); return names
def _wav(f, rate):
    with wave.open(f) as w: sr, ch = w.getframerate(), w.getnchannels(); a = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32)/32768
    if ch > 1: a = a.reshape(-1, ch).mean(1)
    if sr != rate: a = np.interp(np.arange(int(len(a)*rate/sr))*sr/rate, np.arange(len(a)), a).astype(np.float32)
    k = np.flatnonzero(np.abs(a) > .006)
    if len(k): a = a[max(0, k[0] - int(.05*rate)):k[-1] + int(.12*rate)]
    n = rate//50; r = np.sqrt((a[:len(a)//n*n].reshape(-1, n)**2).mean(1)); s = np.sqrt((r[r > r.max()*.06]**2).mean()) if len(r) and r.max() > 0 else 1.
    a = a*(.115/s); top = np.abs(a).max() if len(a) else 1.; return a*(min(1., .92/top) if top else 1.)
def _pad(n, rate, a0):
    """a quiet chord as background; a0: number of its first sample"""
    t = (np.arange(n) + a0)/rate; s = np.zeros(n)
    for f, p in ((110, 0), (164.81, 1.1), (220, 2), (261.63, 2.9), (329.63, 3.7)): s += np.sin(2*np.pi*f*t + .4*np.sin(2*np.pi*.07*t + p))*(.6 + .4*np.sin(2*np.pi*.05*t + p))
    return (s/5).astype(np.float32)


# ============================================================================================ from words to a timetable
def _turns(scenes, pick):
    """who says what: the voices change after 25 to 50 words, after a question, and usually with a new scene"""
    who, n, out, asked = 'f', 0, [], False
    for s, js in zip(scenes, pick):
        if n >= 14: who, n = ('m' if who == 'f' else 'f'), 0
        for j in js:
            for q in sentences(s['say'][j][1].lstrip('+')):
                w = len(q.split())
                if n and (n >= 26 or n + w > 52 or (asked and n > 5)) and not re.match(r'(It|They|But|So|And|That|This|These|Those|Its|Their|He|She|Then|Or)\b', q) or n + w > 75: who, n = ('m' if who == 'f' else 'f'), 0
                out.append([s, j, who, q]); n += w; asked = q.endswith('?')
    return out
def timetable(scenes, target, work, log, progress):
    """speaks the words and gives every scene, line and caption its time. Returns dict(scenes, total, audio, rate, voices)"""
    pick, est = choose(scenes, None if target is None else target*1.06)
    idx = {id(s): i for i, s in enumerate(scenes)}
    def say(pick):
        T = _turns(scenes, pick); items = []
        for s, j, who, q in T: key = '%02d_%02d_%s_%08x' % (idx[id(s)], j, who, _hash(q)); items.append((key, who, q))
        return T, items
    T, items = say(pick); names = speak(items, work, lambda k, n: progress(2 + 13*k/n, 'speaking the words (%d of %d)' % (k, n))); rate = 16000
    if names:
        try: rate = wave.open(os.path.join(work, items[0][0] + '.wav')).getframerate()
        except Exception: pass
    else: log('No voice was found on this computer: the film has captions but no speech.')
    snd = {}
    def clip(key, q):
        if key not in snd: snd[key] = _wav(os.path.join(work, key + '.wav'), rate) if names else np.zeros(int(rate*(.7 + len(q.split())/2.6)), np.float32)
        return snd[key]
    def lay(pick, T, items, stretch=0.):
        t = LEAD; by = {}; last = None; caps = []; put = []
        for (s, j, who, q), (key, _, _) in zip(T, items):
            i = idx[id(s)]; a = clip(key, q)
            if last is not None: t += (PAUSE_SCENE + stretch) if last[0] != i else (PAUSE_TURN if last[1] != who else PAUSE_LINE)
            by.setdefault(i, []).append((t, j)); put.append((t, a)); d = len(a)/rate; caps += _captions(q, t, t + d, who); t += d; last = (i, who)
        return t + TAIL, by, caps, put
    total, by, caps, put = lay(pick, T, items)
    if target is not None and total > target*1.04:                                     # spoken more slowly than expected: leave out the last things that were added
        real = {}
        for (s, j, who, q), (key, _, _) in zip(T, items): real[idx[id(s)], j] = real.get((idx[id(s)], j), 0) + len(clip(key, q))/rate + PAUSE_LINE
        lines = {id(x): (i, j) for i, s in enumerate(scenes) for j, x in enumerate(s['say'])}; look = {}
        for i, s in enumerate(scenes):
            for j in range(len(s['say'])): look[s['say'][j][1].lstrip('+')] = real.get((i, j), 1e6)
        pick, _ = choose(scenes, target*1.02, lambda x: look.get(x, 1e6)); T, items = say(pick); names2 = speak(items, work) if names else None; total, by, caps, put = lay(pick, T, items)
    used = sorted(by)
    if target is not None and total < target and len(used) > 1: total, by, caps, put = lay(pick, T, items, min(.9, (target - total)/(len(used) - 1)))
    out = []
    for k, i in enumerate(used):
        s = scenes[i]; t0 = 0. if k == 0 else out[-1]['t1']; first = by[i][0][0]
        t1 = total if k == len(used) - 1 else (by[used[k + 1]][0][0] - .45)
        seg, seen = [], set(); show = s['show']
        if show is not None: seg.append((t0, show))
        for t, j in by[i]:
            if j in seen: continue
            seen.add(j)
            if len(s['say'][j]) > 2 and s['say'][j][2] is not None:
                if t - .15 <= first or (seg and t - .15 - seg[-1][0] < 1.2): seg = seg[:-1] + [(seg[-1][0] if seg else t0, s['say'][j][2])]
                else: seg.append((t - .15, s['say'][j][2]))
        if not seg: seg = [(t0, None)]
        out.append(dict(title=s['title'], badge=s['badge'], card=s.get('card'), t0=t0, t1=t1, seg=seg))
    n = int(total*rate) + rate; mix = np.zeros(n, np.float32)
    for t, a in put: k = int(t*rate); mix[k:k + len(a)] += a[:max(0, n - k)]
    return dict(scenes=out, caps=caps, total=total, audio=mix[:int(total*rate)], rate=rate, voices=names)
def _hash(s):
    import zlib
    return zlib.crc32(s.encode('utf-8'))
def _captions(q, a, b, who):
    """one sentence -> captions of at most about 115 letters"""
    out = ['']
    for cl in (re.split(r'(?<=[,;:])\s+', q) if len(q) > 115 else [q]):
        if out[-1] and len(out[-1]) + len(cl) > 114: out.append(cl)
        else: out[-1] = (out[-1] + ' ' + cl).strip()
    fin = []
    for x in out:
        while len(x) > 150: k = x.rfind(' ', 0, len(x)//2 + 20); fin.append(x[:k]); x = x[k + 1:]
        fin.append(x)
    e = np.cumsum([0] + [len(x) + 6 for x in fin])/float(sum(len(x) + 6 for x in fin))*(b - a) + a; return [(float(e[i]), float(e[i + 1]), x, who) for i, x in enumerate(fin)]


# ============================================================================================ drawing
_fonts = {}
def font(px, bold=False):
    from PIL import ImageFont
    px = max(6, int(round(px)))
    if (px, bold) not in _fonts:
        for f in (('segoeuib.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf') if bold else ('segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf', 'Arial.ttf')):
            try: _fonts[px, bold] = ImageFont.truetype(f, px); break
            except Exception: pass
        else:
            try: import matplotlib; _fonts[px, bold] = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), px)
            except Exception: _fonts[px, bold] = ImageFont.load_default(px)
    return _fonts[px, bold]
def ease(x): x = min(max(float(x), 0.), 1.); return x*x*(3 - 2*x)
def mix(a, b, f): return tuple(int(p + (q - p)*f) for p, q in zip(a, b))
_MAPS = {'turbo': [(48, 18, 59), (70, 107, 227), (40, 188, 235), (50, 242, 152), (164, 252, 60), (237, 208, 39), (251, 126, 33), (210, 49, 5), (122, 4, 3)],
         'viridis': [(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142), (31, 158, 137), (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37)],
         'inferno': [(8, 10, 30), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21), (250, 193, 39), (252, 255, 164)],
         'coolwarm': [(59, 76, 192), (123, 159, 249), (192, 212, 245), (221, 221, 221), (242, 203, 183), (238, 132, 104), (180, 4, 38)], 'grey': [(10, 14, 30), (240, 240, 245)]}
def colours(v, cmap='turbo'):
    """0..1 -> RGB (uint8); gaps get the panel colour"""
    v = np.asarray(v, float); m = np.array(_MAPS.get(cmap, _MAPS['turbo']), float); q = np.clip(np.nan_to_num(v), 0, 1)*(len(m) - 1); i = np.minimum(q.astype(int), len(m) - 2); f = (q - i)[..., None]
    out = m[i]*(1 - f) + m[i + 1]*f; out[~np.isfinite(v)] = PANEL; return out.astype(np.uint8)
def limits(Z, lim=None, robust=True):
    if lim is not None: return float(lim[0]), float(lim[1])
    q = Z[np.isfinite(Z)]
    if not q.size: return 0., 1.
    a, b = (np.percentile(q, [1, 99.7]) if robust and q.size > 50 else (q.min(), q.max())); return (float(a), float(b)) if b > a else (float(a) - .5, float(a) + .5)
def ticks(a, b, n=6):
    if not (math.isfinite(a) and math.isfinite(b)) or a == b: return [a]
    lo, hi = min(a, b), max(a, b); s = 10**math.floor(math.log10((hi - lo)/n)); r = (hi - lo)/n/s; s *= 1 if r < 1.5 else 2 if r < 3.5 else 5 if r < 7.5 else 10
    k = np.arange(math.ceil(lo/s - 1e-9), math.floor(hi/s + 1e-9) + 1)*s; return [float(round(x, 12)) for x in k]
def tlabel(v, fmt, lo=0, hi=1):
    if fmt in ('date', 'time', 'datetime'):
        try: q = time.gmtime(v); return time.strftime({'date': '%d %b %y' if hi - lo > 86400*300 else '%d %b', 'time': '%H:%M' if hi - lo > 300 else '%H:%M:%S', 'datetime': '%d %b %H:%M'}[fmt], q)
        except Exception: return ''
    if callable(fmt): return fmt(v)
    a = max(abs(lo), abs(hi)); s = '%.6g' % v if a < 1e6 and (a >= 1e-3 or a == 0) else '%.3g' % v; return s.replace('-', '−')
def tticks(a, b, fmt, n=6):
    if fmt in ('date', 'time', 'datetime') and b > a:
        for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 432000, 864000, 2592000, 5184000, 7776000, 15552000, 31536000):
            if (b - a)/s <= n + 1: return [s*k for k in range(int(math.ceil(a/s)), int(b//s) + 1)]
    return ticks(a, b, n)
class Canvas(object):
    """Drawing surface of the picture area: 1840 x 796 units, whatever the size of the film. Drawn twice as large and shrunk, so edges are smooth."""
    def __init__(s, k, w=BW, h=BH, bg=BG, ss=2, base=None):
        from PIL import Image, ImageDraw
        s.ss, s.k, s.w, s.h = ss, k*ss, w, h; s.im = base.copy() if base is not None else Image.new('RGB', (int(round(w*k))*ss, int(round(h*k))*ss), bg); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def _p(s, pts): return [(float(x)*s.k, float(y)*s.k) for x, y in pts]
    def line(s, pts, col=INK, w=3, a=255):
        p = s._p(pts)
        if len(p) > 1: s.d.line(p, fill=tuple(col) + (int(a),), width=max(1, int(round(w*s.k))), joint='curve' if len(p) < 600 else None)
    def poly(s, pts, col, a=255, edge=None, w=2): s.d.polygon(s._p(pts), fill=tuple(col) + (int(a),)); edge and s.line(list(pts) + [pts[0]], edge, w)
    def circle(s, x, y, r, col=None, a=255, edge=None, w=3): s.d.ellipse([(x - r)*s.k, (y - r)*s.k, (x + r)*s.k, (y + r)*s.k], fill=None if col is None else tuple(col) + (int(a),), outline=None if edge is None else tuple(edge) + (int(a),), width=max(1, int(w*s.k)))
    def ellipse(s, x, y, rx, ry, col=None, a=255, edge=None, w=3): s.d.ellipse([(x - rx)*s.k, (y - ry)*s.k, (x + rx)*s.k, (y + ry)*s.k], fill=None if col is None else tuple(col) + (int(a),), outline=None if edge is None else tuple(edge) + (int(a),), width=max(1, int(w*s.k)))
    def arc(s, x, y, r, a0, a1, col=INK, w=3): s.d.arc([(x - r)*s.k, (y - r)*s.k, (x + r)*s.k, (y + r)*s.k], a0, a1, fill=tuple(col), width=max(1, int(w*s.k)))
    def rect(s, x0, y0, x1, y1, col=None, a=255, edge=None, w=3, r=0): s.d.rounded_rectangle([x0*s.k, y0*s.k, x1*s.k, y1*s.k], r*s.k, fill=None if col is None else tuple(col) + (int(a),), outline=None if edge is None else tuple(edge) + (int(a),), width=max(1, int(w*s.k)))
    def glow(s, x, y, r, col, a=60):
        for q in range(6, 0, -1): s.circle(x, y, r*q/6., col, a/6. + a*(6 - q)/14.)
    def arrow(s, x0, y0, x1, y1, col=INK, w=4, head=18, a=255):
        q = math.atan2(y1 - y0, x1 - x0); s.line([(x0, y0), (x1 - head*.8*math.cos(q), y1 - head*.8*math.sin(q))], col, w, a); s.poly([(x1, y1), (x1 - head*math.cos(q - .42), y1 - head*math.sin(q - .42)), (x1 - head*math.cos(q + .42), y1 - head*math.sin(q + .42))], col, a)
    def text(s, x, y, t, size=30, col=INK, anchor='mm', bold=False, a=255, halo=False):
        f = font(size*s.k, bold); kw = dict(stroke_width=max(1, int(size*s.k*.09)), stroke_fill=BG + (int(a),)) if halo else {}; s.d.text((x*s.k, y*s.k), str(t), font=f, fill=tuple(col) + (int(a),), anchor=anchor, **kw)
    def width(s, t, size=30, bold=False): return font(size*s.k, bold).getlength(str(t))/s.k
    def wrap(s, t, size, w, bold=False):
        out = ['']
        for q in str(t).split():
            n = (out[-1] + ' ' + q).strip()
            if out[-1] and s.width(n, size, bold) > w: out.append(q)
            else: out[-1] = n
        return out
    def fit(s, t, size, w, bold=False):
        while size > 12 and s.width(t, size, bold) > w: size -= 1
        return size
    def paste(s, im, x, y, w, h):
        """a picture (PIL) into the rectangle x, y, w, h"""
        from PIL import Image
        q = (max(1, int(round(w*s.k))), max(1, int(round(h*s.k)))); s.im.paste(im.resize(q, Image.BILINEAR), (int(round(x*s.k)), int(round(y*s.k))))
    def vtext(s, x, y, t, size=28, col=DIM):
        from PIL import Image, ImageDraw
        f = font(size*s.k); w, h = int(f.getlength(t)) + 8, int(size*s.k*1.5); q = Image.new('L', (w, h), 0); ImageDraw.Draw(q).text((w//2, h//2), t, font=f, fill=255, anchor='mm'); q = q.rotate(90, expand=True)
        s.im.paste(Image.new('RGB', q.size, tuple(col)), (int(x*s.k - q.width/2), int(y*s.k - q.height/2)), q)
    def done(s): return s.im.reduce(s.ss) if s.ss > 1 else s.im
def _title(c, caption):
    if caption: c.text(c.w/2, 26, caption, c.fit(caption, 34, c.w - 60, True), ACC, bold=True)
    return 58 if caption else 8
def _axes(c, box, xr, yr, xl, yl, xfmt=None, yfmt=None, logx=False, logy=False):
    """frame, grid and numbers; returns the functions x -> units, y -> units"""
    x0, y0, x1, y1 = box; c.rect(x0, y0, x1, y1, PANEL); g = lambda v, l: np.log10(np.maximum(v, 1e-300)) if l else np.asarray(v, float)
    a, b = float(g(xr[0], logx)), float(g(xr[1], logx)); p, q = float(g(yr[0], logy)), float(g(yr[1], logy)); fx = lambda v: x0 + (g(v, logx) - a)/((b - a) or 1)*(x1 - x0); fy = lambda v: y1 - (g(v, logy) - p)/((q - p) or 1)*(y1 - y0)
    tx = [10.**k for k in range(int(math.ceil(min(a, b))), int(math.floor(max(a, b))) + 1)] if logx and abs(b - a) >= 1 else tticks(min(xr), max(xr), xfmt, 8)
    ty = [10.**k for k in range(int(math.ceil(min(p, q))), int(math.floor(max(p, q))) + 1)] if logy and abs(q - p) >= 1 else tticks(min(yr), max(yr), yfmt, 6)
    for v in tx: X = float(fx(v)); c.line([(X, y0), (X, y1)], GRID, 1.5); c.text(X, y1 + 24, tlabel(v, xfmt, min(xr), max(xr)), 25, INK)
    for v in ty: Y = float(fy(v)); c.line([(x0, Y), (x1, Y)], GRID, 1.5); c.text(x0 - 12, Y, tlabel(v, yfmt, min(yr), max(yr)), 25, INK, 'rm')
    c.rect(x0, y0, x1, y1, None, edge=(109, 132, 181), w=2)
    if xl: c.text((x0 + x1)/2, y1 + 62, xl, 29, DIM)
    if yl: c.vtext(x0 - 118, (y0 + y1)/2, yl)
    return fx, fy
def _bar(c, x, y0, y1, lo, hi, label, cmap):
    from PIL import Image
    c.paste(Image.fromarray(colours(np.linspace(1, 0, 128)[:, None], cmap)), x, y0, 26, y1 - y0); c.rect(x, y0, x + 26, y1, None, edge=(109, 132, 181), w=2)
    for v in ticks(lo, hi, 5): c.text(x + 34, y1 - (v - lo)/((hi - lo) or 1)*(y1 - y0), tlabel(v, None, lo, hi), 23, INK, 'lm')
    if label: c.vtext(x + 126, (y0 + y1)/2, label, 26)


class _Vis(object):
    def __init__(s, v, k, art): s.v, s.k, s.art = v, k, art; s.setup()
    def setup(s): pass
    def key(s, u, t): return ('t', round(t*FPS))
class _Shot(_Vis):
    def setup(s):
        from PIL import Image
        v = s.v; s.im = Image.fromarray(v['img']); s.top = 58 if v['caption'] else 6; A = (BW, BH - s.top - 6); r = s.im.width/float(s.im.height); s.w, s.h = (A[0], A[0]/r) if A[0]/A[1] < r else (A[1]*r, A[1])
        f = v['focus']; s.f1 = (0., 0., 1., 1.)
        if f:                                                                        # the part to show, widened to the shape of the picture
            cx, cy, z = (f[0] + f[2])/2., (f[1] + f[3])/2., min(1., max(f[2] - f[0], f[3] - f[1])); x0, y0 = min(max(cx - z/2, 0), 1 - z), min(max(cy - z/2, 0), 1 - z); s.f1 = (x0, y0, x0 + z, y0 + z)
        elif min(s.im.size) > 500: s.f1 = (.012, .012, .988, .988)
    def key(s, u, t): return ('z', round(ease((t - .8)/3.2 if s.v['focus'] else u), 4), s.v['mark'] is not None and round(min(t, 5), 1))
    def draw(s, u, t):
        from PIL import Image
        v = s.v; e = ease((t - .8)/3.2 if v['focus'] else u); r = [a + (b - a)*e for a, b in zip((0, 0, 1, 1), s.f1)]; W, H = s.im.size; c = Canvas(s.k, ss=1); _title(c, v['caption']); x, y = (BW - s.w)/2, s.top + (BH - s.top - 6 - s.h)/2
        q = (int(round(s.w*s.k)), int(round(s.h*s.k))); p = s.im.resize(q, Image.BICUBIC if q[0] > W*(r[2] - r[0])*.8 else Image.BOX if q[0] < W*.4 else Image.BILINEAR, box=(r[0]*W, r[1]*H, r[2]*W, r[3]*H)) if q[0] >= W*(r[2] - r[0]) else s.im.resize(q, Image.LANCZOS, box=(r[0]*W, r[1]*H, r[2]*W, r[3]*H))
        c.rect(x - 3, y - 3, x + s.w + 3, y + s.h + 3, (90, 120, 175)); c.im.paste(p, (int(x*s.k), int(y*s.k)))
        if v['mark']:
            m = v['mark']; a = ease((t - 1.2)/.8); g = lambda i, z: (m[i] - r[i % 2])/(r[i % 2 + 2] - r[i % 2])*z
            if a > 0: c.rect(x + g(0, s.w), y + g(1, s.h), x + g(2, s.w), y + g(3, s.h), None, 255*a, ACC, 6 + 2*math.sin(min(t, 5)*3), 10)
        return c.done()
class _Line(_Vis):
    def setup(s):
        v = s.v; x = v['x']; fx = np.isfinite(x) & (x > 0 if v['logx'] else True); s.xr = (np.min(x[fx]), np.max(x[fx])) if fx.any() else (0, 1)
        if s.xr[0] == s.xr[1]: s.xr = (s.xr[0] - .5, s.xr[1] + .5)
        ys = np.concatenate([y[np.isfinite(y) & (y > 0 if v['logy'] else True)].ravel() for y, _ in v['ys']] + ([q[np.isfinite(q)] for q in v['band']] if v['band'] else [])); a, b = (ys.min(), ys.max()) if ys.size else (0, 1)
        if a == b: a, b = a - .5, b + .5
        s.yr = v['yrange'] or ((a/1.3, b*1.6) if v['logy'] else (a - .05*(b - a), b + (.16 if v['marks'] else .07)*(b - a)))
        c = Canvas(s.k); top = _title(c, v['caption']); s.box = (168, top + 14, BW - 40, BH - 92); s.fx, s.fy = _axes(c, s.box, s.xr, s.yr, v['xlabel'], v['ylabel'], v['xfmt'], None, v['logx'], v['logy']); L = [(n, COL[i % 6]) for i, (_, n) in enumerate(v['ys']) if n]; X = s.box[2] - 18
        s.legend = L; s.base = c.im; s.pts, s.cut = [], []; n = 1500
        for y, _ in v['ys']:
            k = np.isfinite(x) & np.isfinite(y)
            if v['logx']: k &= x > 0
            if v['logy']: k &= y > 0
            X, Y = x[k], y[k]; d, j = np.diff(X), np.diff(np.where(k)[0]); g = np.where((j > 3) & (d > 8*np.median(d)))[0] if len(d) > 8 and (d > 0).all() else []; s.cut.append([float(s.fx((X[i] + X[i + 1])/2)) for i in g[:400]])      # missing samples leave a gap in the line; evenly sparse ones do not
            if len(X) > 2*n and not v['dots']:                                       # many points: keep the lowest and highest of each step
                e = np.linspace(0, len(X), n + 1).astype(int); ix = sorted(set(q for p, r in zip(e, e[1:]) if r > p for q in (p + int(np.argmin(Y[p:r])), p + int(np.argmax(Y[p:r]))))); X, Y = X[ix], Y[ix]
            elif len(X) > 6000: q = np.linspace(0, len(X) - 1, 6000).astype(int); X, Y = X[q], Y[q]
            s.pts.append(np.c_[s.fx(X), np.clip(s.fy(Y), s.box[1], s.box[3])])
    def key(s, u, t): return ('l', round(min(u/.55, 1), 4), min(int(max(0, u - .55)/.06*5), 5*len(s.v['marks']) + 5))
    def draw(s, u, t):
        v = s.v; r = ease(u/.55); c = Canvas(s.k, base=s.base); lim = s.box[0] + r*(s.box[2] - s.box[0])
        if v['band']:
            k = np.isfinite(v['band'][0]) & np.isfinite(v['band'][1]); X = s.fx(v['x'][k]); q = X <= lim; p = list(zip(X[q], np.clip(s.fy(v['band'][0][k][q]), s.box[1], s.box[3]))) + list(zip(X[q], np.clip(s.fy(v['band'][1][k][q]), s.box[1], s.box[3])))[::-1]
            if len(p) > 3: c.poly(p, COL[0], 60)
        for X, n in v['vlines']:
            X = float(s.fx(X))
            if s.box[0] <= X <= lim: c.line([(X, s.box[1]), (X, s.box[3])], ACC, 2, 160); n and c.text(X + 8, s.box[1] + 22, n, 24, ACC, 'lm')
        for i, p in enumerate(s.pts):
            q = p[p[:, 0] <= lim + .01] if len(p) and p[0, 0] <= p[-1, 0] else p[:max(2, int(r*len(p)))]
            if v['dots']:
                for X, Y in q: c.circle(X, Y, 4.5 if len(p) < 1500 else 3, COL[i % 6], 220)
            elif len(q) > 1:
                if v['fill'] and i == 0: c.poly([(q[0, 0], s.box[3])] + list(map(tuple, q)) + [(q[-1, 0], s.box[3])], COL[0], 55)
                for e in np.split(q, np.searchsorted(q[:, 0], s.cut[i])) if s.cut[i] else [q]: len(e) > 1 and c.line(e, COL[i % 6], 4 if len(p) < 1200 else 2.4)
                r < 1 and c.glow(q[-1, 0], q[-1, 1], 16, COL[i % 6], 120)
        y = s.box[1] + 26
        for n, col in s.legend: w = c.width(n, 26); c.rect(s.box[2] - w - 78, y - 19, s.box[2] - 10, y + 19, BG, 190, r=6); c.line([(s.box[2] - w - 68, y), (s.box[2] - w - 34, y)], col, 6); c.text(s.box[2] - 20, y, n, 26, INK, 'rm'); y += 42
        for j, m in enumerate(v['marks']):
            a = ease((u - .56 - .06*j)/.06)
            if a <= 0: continue
            X, Y = float(s.fx(m[0])), float(np.clip(s.fy(m[1]), s.box[1], s.box[3])); c.circle(X, Y, 11, None, 255*a, ACC, 4); w = c.width(m[2], 27, True)/2 + 14; tx = min(max(X, s.box[0] + w), s.box[2] - w); ty = Y - 36 if Y - 60 > s.box[1] else Y + 38
            c.rect(tx - w, ty - 20, tx + w, ty + 20, BG, 215*a, r=8); c.text(tx, ty, m[2], 27, ACC, bold=True, a=255*a)
        return c.done()
class _Heat(_Vis):
    def setup(s):
        from PIL import Image
        v = s.v; s.lo, s.hi = limits(v['Z'], v['lim']); c = Canvas(s.k); top = _title(c, v['caption']); s.box = (168, top + 14, BW - 190, BH - 92); yr = v['yr'][::-1] if v['down'] else v['yr']
        s.fx, s.fy = _axes(c, s.box, v['xr'], yr, v['xlabel'], v['ylabel'], v['xfmt'], v['yfmt']); _bar(c, s.box[2] + 26, s.box[1] + 10, s.box[3] - 10, s.lo, s.hi, v['zlabel'], v['cmap']); s.base = c.im
        Z = v['Z'] if v['down'] else v['Z'][::-1]; s.im = Image.fromarray(colours((Z - s.lo)/(s.hi - s.lo), v['cmap'])); x0, y0, x1, y1 = s.box; q = c.k; s.im = s.im.resize((int((x1 - x0)*q), int((y1 - y0)*q)), Image.BILINEAR if Z.shape[1] > 200 else Image.NEAREST)
    def key(s, u, t): return ('h', round(min(u/.6, 1), 4))
    def draw(s, u, t):
        c = Canvas(s.k, base=s.base); r = ease(u/.6); h = max(1, int(s.im.height*r)); x0, y0, x1, y1 = s.box
        if s.v['down']: c.im.paste(s.im.crop((0, 0, s.im.width, h)), (int(x0*c.k), int(y0*c.k))); Y = y0 + r*(y1 - y0)
        else: c.im.paste(s.im.crop((0, s.im.height - h, s.im.width, s.im.height)), (int(x0*c.k), int(y0*c.k) + s.im.height - h)); Y = y1 - r*(y1 - y0)
        if r < 1: c.line([(x0, Y), (x1, Y)], ACC, 4)
        return c.done()
class _View(object):
    """turning view: box of size (a, b, h) -> units on the canvas"""
    def __init__(s, az, el, size, cx, cy, scale):
        a, e = math.radians(az), math.radians(el); s.m = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a)*math.sin(e), math.cos(a)*math.sin(e), math.cos(e)], [math.sin(a)*math.cos(e), math.cos(a)*math.cos(e), -math.sin(e)]]); s.c = (cx, cy, scale); s.size = size
    def __call__(s, x, y, z):
        """x, y in -1..1, z in 0..1 -> (X, Y, depth)"""
        p = np.stack([np.asarray(x, float)*s.size[0], np.asarray(y, float)*s.size[1], np.asarray(z, float)*s.size[2] - s.size[2]*.45]); q = np.tensordot(s.m, p, 1); f = 1/(1 + q[2]*.11); return s.c[0] + q[0]*f*s.c[2], s.c[1] - q[1]*f*s.c[2], q[2]
def _view(v, u, size, caption):
    """the view at u, with one scale and place for the whole turn: the box, its numbers and the names of its axes stay inside the picture"""
    k = ('fit', tuple(v['spin']), v['el'], size)
    if k not in v:
        lo, hi = np.array([1e9, 1e9]), np.array([-1e9, -1e9])
        for a in np.linspace(v['spin'][0], v['spin'][1], 13):
            q = np.array([_View(a, v['el'], size, 0, 0, 1.)(*p)[:2] for p in [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (0, 1.1)] + [(x, y*1.10, 0) for x in (-1, 1) for y in (-1, 1)] + [(x*1.32, 0, 0) for x in (-1, 1)] + [(0, y*1.30, 0) for y in (-1, 1)]]); lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
        top, W, H = 74 if caption else 20, BW - 440, BH - (74 if caption else 20) - 44; f = min(W/(hi[0] - lo[0]), H/(hi[1] - lo[1])); v[k] = (f, 120 + W/2 - f*(lo[0] + hi[0])/2, top + H/2 - f*(lo[1] + hi[1])/2)
    f, cx, cy = v[k]; return _View(v['spin'][0] + (v['spin'][1] - v['spin'][0])*u, v['el'], size, cx, cy, f)
def _frame3(c, V, v, xr, yr, zr, zfmt=None):
    """floor, back walls, numbers and names of the axes, on the sides that face away from the text"""
    P = lambda x, y, z: tuple(float(q) for q in V(x, y, z)[:2]); D = lambda x, y: float(V(x, y, .5)[2]); bx = 1 if D(1, 0) > D(-1, 0) else -1; by = 1 if D(0, 1) > D(0, -1) else -1
    c.poly([P(-1, -1, 0), P(1, -1, 0), P(1, 1, 0), P(-1, 1, 0)], (13, 32, 70)); c.poly([P(bx, -1, 0), P(bx, 1, 0), P(bx, 1, 1), P(bx, -1, 1)], (11, 28, 62)); c.poly([P(-1, by, 0), P(1, by, 0), P(1, by, 1), P(-1, by, 1)], (12, 30, 66))
    ax = lambda t, r: -1 + 2*(t - r[0])/((r[1] - r[0]) or 1)
    for t in tticks(min(xr), max(xr), v.get('xfmt'), 5): q = ax(t, xr); c.line([P(q, -1, 0), P(q, 1, 0)], GRID, 1.5); c.line([P(q, by, 0), P(q, by, 1)], GRID, 1.5); X, Y = P(q, -by*1.10, 0); c.text(X, Y + 12, tlabel(t, v.get('xfmt'), min(xr), max(xr)), 23, INK)
    for t in tticks(min(yr), max(yr), v.get('yfmt'), 5): q = ax(t, yr); c.line([P(-1, q, 0), P(1, q, 0)], GRID, 1.5); c.line([P(bx, q, 0), P(bx, q, 1)], GRID, 1.5); X, Y = P(-bx*1.09, q, 0); c.text(X, Y + 12, tlabel(t, v.get('yfmt'), min(yr), max(yr)), 23, INK)
    L = P(-bx, by, 0), P(bx, -by, 0); zx, zy = (-bx, by) if L[0][0] < L[1][0] else (bx, -by)
    for t in ticks(zr[0], zr[1], 4): q = (t - zr[0])/((zr[1] - zr[0]) or 1); c.line([P(bx, -1, q), P(bx, 1, q)], GRID, 1.5); c.line([P(-1, by, q), P(1, by, q)], GRID, 1.5); X, Y = P(zx, zy, q); c.text(X - 14, Y, tlabel(t, zfmt, *zr), 23, INK, 'rm')
    X, Y = P(0, -by*1.30, 0); c.text(X, Y + 22, v['xlabel'], 27, DIM, halo=True); X, Y = P(-bx*1.32, 0, 0); c.text(X, Y + 22, v['ylabel'], 27, DIM, halo=True); X, Y = P(zx, zy, 1.13); c.text(max(X, c.width(v['zlabel'], 27)/2 + 8), Y - 4, v['zlabel'], 27, DIM, halo=True)
class _Turning(_Vis):
    def key(s, u, t): return ('3', round(t*FPS)//2)
class _Surface(_Turning):
    def setup(s):
        v = s.v; Z = v['Z']; s.zr = limits(Z, v['zlim'], False) if v['zlim'] else limits(Z); C = v['C'] if v['C'] is not None else Z; s.lo, s.hi = limits(C, v['lim']); s.z = np.clip((Z - s.zr[0])/(s.zr[1] - s.zr[0]), 0, 1); ny, nx = Z.shape
        s.X, s.Y = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny)); f = lambda A: (A[:-1, :-1] + A[1:, :-1] + A[:-1, 1:] + A[1:, 1:])/4; s.ok = np.isfinite(f(s.z)); s.col = colours((f(C) - s.lo)/(s.hi - s.lo), v['cmap']).astype(float)
        gy, gx = np.gradient(np.nan_to_num(s.z)*2.2, 2./max(1, ny - 1), 2./max(1, nx - 1)); s.sh = f(np.clip(.86 + .16*(-gx*.5 + gy*.35)/np.sqrt(1 + gx*gx + gy*gy)*1.6, .55, 1.12)); s.size = (1.5, 1.05, .82)
    def draw(s, u, t):
        v = s.v; c = Canvas(s.k); _title(c, v['caption']); V = _view(v, u, s.size, v['caption']); _frame3(c, V, v, v['xr'], v['yr'], s.zr); g = ease(t/2.2)
        X, Y, D = V(s.X, s.Y, np.nan_to_num(s.z)*g); q = np.stack([X, Y], -1)*c.k; d = (D[:-1, :-1] + D[1:, 1:]).ravel(); o = np.argsort(-d); ny, nx = s.z.shape; K = np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], 2).reshape(-1, 8)[o].tolist(); co = np.clip(s.col*s.sh[..., None], 0, 255).astype(int).reshape(-1, 3)[o].tolist(); ok = s.ok.ravel()[o].tolist(); P = c.d.polygon
        for p, a, b in zip(K, co, ok):
            if b: P(p, fill=tuple(a))
        _bar(c, BW - 172, 150, BH - 150, s.lo, s.hi, v['clabel'] or (v['zlabel'] if v['C'] is None else ''), v['cmap']); return c.done()
class _Cloud(_Turning):
    def setup(s):
        v = s.v; r = [limits(v[q], None, False) for q in 'xyz']
        if v['equal']: h = max(b - a for a, b in r)/2; r = [((a + b)/2 - h, (a + b)/2 + h) for a, b in r]
        s.r = r; f = lambda q, a: (q - a[0])/(a[1] - a[0]); s.p = (2*f(v['x'], r[0]) - 1, 2*f(v['y'], r[1]) - 1, f(v['z'], r[2])); cc = v['c'] if v['c'] is not None else v['z']; s.lo, s.hi = limits(cc, v['lim']); s.col = colours((cc - s.lo)/(s.hi - s.lo), v['cmap']); s.size = (1.1, 1.1, 1.05) if v['equal'] else (1.45, 1.05, .9)
        s.o = None if v['t'] is None else (v['t'] - np.nanmin(v['t']))/(np.ptp(v['t']) or 1)
    def draw(s, u, t):
        v = s.v; c = Canvas(s.k); _title(c, v['caption']); V = _view(v, u, s.size, v['caption']); _frame3(c, V, v, *s.r); X, Y, D = V(*s.p); n = len(X); now = min(u/.8, 1.)
        k = np.ones(n, bool) if s.o is None else s.o <= now
        if s.o is None and t < 1.6: k = np.arange(n) % 97 < 97*ease(t/1.6)
        if v['joined']:
            ix = np.flatnonzero(k)
            for a, b in zip(ix, ix[1:]): c.line([(X[a], Y[a]), (X[b], Y[b])], s.col[b], 4)
            if len(ix) and now < 1: c.glow(X[ix[-1]], Y[ix[-1]], 20, ACC, 130)
        else:
            f = v['size']*(1 - .16*D); new = np.zeros(n) if s.o is None else np.clip(1 - (now - s.o)/.04, 0, 1)
            for i in np.argsort(-D):
                if k[i]: r = f[i]*(1 + 1.4*new[i]); c.circle(X[i], Y[i], max(1.2, r), s.col[i], 225)
        for q in v['star'] or []:
            g = [2*(q[i] - s.r[i][0])/(s.r[i][1] - s.r[i][0]) - 1 for i in range(2)] + [(q[2] - s.r[2][0])/(s.r[2][1] - s.r[2][0])]; x, y, _ = V(*g); c.glow(float(x), float(y), 18, ACC, 160); c.text(float(x) + 16, float(y) - 18, q[3], 26, ACC, 'lm', True, halo=True)
        if v['tlabels'] and s.o is not None: a, b = float(np.nanmin(v['t'])), float(np.nanmax(v['t'])); L = [w for q, w in v['tlabels'] if q <= a + now*(b - a) + 1e-9]; L and c.text(40, 90, L[-1], 40, ACC, 'lm', True)
        if v['c'] is not None or not v['joined']: _bar(c, BW - 172, 150, BH - 150, s.lo, s.hi, v['clabel'] or ('' if v['c'] is not None else v['zlabel']), v['cmap'])
        return c.done()
class _Bars(_Vis):
    def key(s, u, t): return ('b', round(min(t, 3.2)*FPS))
    def draw(s, u, t):
        v = s.v; V = v['v']; m, n = V.shape; hi = np.nanmax(V + (np.nan_to_num(v['err']) if v['err'] is not None else 0)); lo = min(0., np.nanmin(V)); hi = max(hi, v['hline'][0] if v['hline'] else hi); hi = hi if hi > lo else lo + 1; c = Canvas(s.k); top = _title(c, v['caption']); box = (168, top + 14 + (44 if v['series'] else 0), BW - 40, BH - 92)
        fx, fy = _axes(c, box, (0, n), (lo*1.08, hi*1.14), '', v['ylabel'], lambda q: ''); w = (box[2] - box[0])/float(n); b = w*.74/m
        for i in range(n):
            size = c.fit(v['names'][i], 27, w - 8); c.text(box[0] + w*(i + .5), box[3] + 30, v['names'][i], size, INK)
            for j in range(m):
                g = ease((t - .3 - 1.2*i/n)/.9); x = box[0] + w*(i + .13) + b*j; y = V[j, i]*g
                if not np.isfinite(y): continue
                c.rect(x + 2, min(float(fy(y)), float(fy(0))), x + b - 2, max(float(fy(y)), float(fy(0))), COL[j % 6] if m > 1 else COL[0])
                if v['err'] is not None and g > .98 and np.isfinite(v['err'][j, i]): e = v['err'][j, i]; X = x + b/2; c.line([(X, float(fy(V[j, i] - e))), (X, float(fy(V[j, i] + e)))], INK, 3)
                if g > .98 and b > 34: c.text(x + b/2 + (24 if v['err'] is not None else 0), float(fy(max(y, 0))) - 18, v['fmt'].format(V[j, i]) if v.get('fmt') else num(V[j, i]), min(26, b*.42), INK, halo=True)
        x = box[0]
        for j, q in enumerate(v['series'] or []): c.rect(x, top + 14, x + 30, top + 42, COL[j % 6]); c.text(x + 40, top + 28, q, 27, INK, 'lm'); x += c.width(q, 27) + 90
        if v['hline']: y = float(fy(v['hline'][0])); c.line([(box[0], y), (box[2], y)], ACC, 3); w = c.width(v['hline'][1], 26); c.rect(box[0] + 8, y - 42, box[0] + w + 28, y - 6, BG, 200, r=6); c.text(box[0] + 18, y - 24, v['hline'][1], 26, ACC, 'lm')
        return c.done()
class _Facts(_Vis):
    def key(s, u, t): return ('f', round(min(t, .8 + .45*len(s.v['items']))*FPS))
    def draw(s, u, t):
        L = s.v['items']; n = len(L); cols = n if n <= 3 else (n + 1)//2; rows = 1 if n <= 3 else 2; c = Canvas(s.k); top = _title(c, s.v['caption']) + 20; w = min(620, (BW - 40*(cols + 1))/cols); h = min(400, (BH - top - 40 - 30*(rows - 1))/rows); x0 = (BW - cols*w - 40*(cols - 1))/2; y0 = top + (BH - top - rows*h - 30*(rows - 1))/2
        for i, (a, b) in enumerate(L):
            q = ease((t - .2 - .45*i)/.6)
            if q <= 0: continue
            x, y = x0 + (i % cols)*(w + 40), y0 + (i//cols)*(h + 30) + 24*(1 - q); c.rect(x, y, x + w, y + h, PANEL, 255*q, ACC, 3, 22); size = c.fit(a, 78, w - 50, True); c.text(x + w/2, y + h*.36, a, size, ACC, bold=True, a=255*q)
            for j, l in enumerate(c.wrap(b, 31, w - 56)): c.text(x + w/2, y + h*.63 + 38*j, l, 31, INK, a=255*q)
        return c.done()
class _Cards(_Vis):
    def key(s, u, t): return ('c', round(min(t, 1. + .6*len(s.v['items']))*FPS))
    def draw(s, u, t):
        L = s.v['items']; n = len(L); c = Canvas(s.k); top = _title(c, s.v['caption']) + 24; w = min(600, (BW - 36*(n + 1))/n); x0 = (BW - n*w - 36*(n - 1))/2; h = min(BH - top - 40, max(150 + 46*len(c.wrap(a, 38, w - 40, True)) + sum(len(c.wrap(p, 30, w - 50))*37.5 + 16 for p in b) for a, b in L)); top += max(0, (BH - top - 40 - h)*.4)
        for i, (a, b) in enumerate(L):
            q = ease((t - .2 - .6*i)/.7)
            if q <= 0: continue
            x, y = x0 + i*(w + 36), top + 24*(1 - q); c.rect(x, y, x + w, y + h, PANEL, 255*q, ACC, 3, 22); Y = y + 56
            for l in c.wrap(a, 38, w - 40, True): c.text(x + w/2, Y, l, 38, ACC, bold=True, a=255*q); Y += 46
            Y += 16; size = 30
            while size > 20 and Y + sum(len(c.wrap(p, size, w - 50))*size*1.25 + 16 for p in b) > y + h - 20: size -= 1
            for p in b:
                for l in c.wrap(p, size, w - 50): c.text(x + w/2, Y, l, size, INK, a=255*q); Y += size*1.25
                Y += 16
        return c.done()
class _Art(_Vis):
    def draw(s, u, t):
        c = Canvas(s.k); f = getattr(s.art, 'art_' + s.v['name']); f(_here(), c, u, t, s.v['data']); _title(c, s.v['caption']); return c.done()
_KIND = dict(shot=_Shot, line=_Line, heat=_Heat, surface=_Surface, cloud=_Cloud, bars=_Bars, facts=_Facts, cards=_Cards, art=_Art)


class Painter(object):
    """draws whole frames of the film; a frame that looks like the one before is not drawn again"""
    def __init__(s, job, tt, size, art=None):
        s.job, s.tt, s.W, s.H, s.k, s.art = job, tt, size[0], size[1], size[0]/float(W0), art; s.vis = {}; s.memo = {}
    def visual(s, i, j):
        if (i, j) not in s.vis:
            for q in [q for q in s.vis if q[0] < i - 1 or (q[0] == i and q[1] < j - 1)]: del s.vis[q]
            v = s.tt['scenes'][i]['seg'][j][1]
            try: s.vis[i, j] = _KIND[v['kind']](v, s.k, s.art) if v else None
            except Exception as e: print('picture %d.%d left out: %s' % (i + 1, j + 1, e)); traceback.print_exc(); s.vis[i, j] = None
        return s.vis[i, j]
    def body(s, i, j, t):
        """(key, function that draws) of the picture area at time t"""
        seg = s.tt['scenes'][i]['seg']; a = seg[j][0]; b = seg[j + 1][0] if j + 1 < len(seg) else s.tt['scenes'][i]['t1']; u = min(max((t - a)/max(b - a, .1), 0), 1); v = s.visual(i, j)
        if v is None: return ('none',), lambda: Canvas(s.k, ss=1).done()
        def f():
            try: return v.draw(u, t - a)
            except Exception as e:
                if (i, j) not in s.memo: s.memo[i, j] = 1; print('picture %d.%d: %s' % (i + 1, j + 1, e)); traceback.print_exc()
                return Canvas(s.k, ss=1).done()
        return (i, j) + tuple(v.key(u, t - a)), f
    def plain(s, i, t):
        """key and drawing function of scene i at time t, without captions"""
        from PIL import Image
        sc = s.tt['scenes'][i]; seg = sc['seg']; card = ease((t - sc['t0'] - .2)/.9) if sc['card'] else 1.
        if sc['card']: t = min(t, sc['t0'] + 1.6)                                    # behind the words of a card the picture stands still
        j = max(q for q in range(len(seg)) if q == 0 or seg[q][0] <= t); k1, f1 = s.body(i, j, t); a = (t - seg[j][0])/.4 if j else 1.
        k0, f0 = s.body(i, j - 1, seg[j][0]) if a < 1 else (None, None)
        def f():
            im = f1()
            if a < 1: im = Image.blend(f0(), im, ease(a))
            fr = Image.new('RGB', (s.W, s.H), BG); fr.paste(im, (int(round(BOX[0]*s.k)), int(round(BOX[1]*s.k))))
            if sc['card']: return Image.blend(fr, s.once(('card', i), lambda: s.card(sc, fr)), card)
            h = s.once(('head', i), lambda: s.head(sc)); fr.paste(h, (0, 0)); return fr
        return (i, k1, None if a >= 1 else round(a, 2), round(card, 3)), f
    def once(s, k, f):
        if k not in s.memo:
            if len(s.memo) > 40: s.memo = {q: v for q, v in s.memo.items() if isinstance(v, int)}
            s.memo[k] = f()
        return s.memo[k]
    def card(s, sc, fr):
        """the title or closing card, over the darkened picture"""
        c = Canvas(s.k, W0, H0, ss=1, base=fr); J = s.job; c.rect(0, 0, W0, H0, BG, 222); y = 400; size = c.fit(J['name'], 96, 1560, True); c.text(W0/2, y, J['name'], size, INK, bold=True)
        if sc['card'] == 'title':
            c.text(W0/2, y + 104, J['subtitle'], c.fit(J['subtitle'], 46, 1700), ACC); c.text(W0/2, y + 176, '%s   ·   Lichfield Radio Observatory' % J['version'], 34, INK, a=215); J.get('when') and c.text(W0/2, y + 236, J['when'], 30, DIM)
        else:
            c.text(W0/2, y + 92, 'Lichfield Radio Observatory   ·   www.astronomy.me.uk', 40, ACC); Y = y + 158
            for x in (['Amateur-produced BETA software: no guarantees, use at your own risk. Check results before you rely on them.', 'Problems and feedback: contact@astronomy.me.uk'] + ([J['credits']] if J.get('credits') else []) +
                      ['Synthesised voices%s   ·   made with LRO Film Maker %s' % (': %s and %s' % tuple(s.tt['voices']) if s.tt['voices'] else '', VERSION)]):
                for l in c.wrap(x, 27, 1640): c.text(W0/2, Y, l, 27, INK, a=215); Y += 37
        return c.im
    def head(s, sc):
        """the strip with the title of the scene and the kind of picture"""
        c = Canvas(s.k, W0, 108, ss=2); nm, col = BADGES[sc['badge'][0]]; tx = sc['badge'][1]; ts = c.fit(tx, 22, 520); w = max(c.width(nm, 28, True), c.width(tx, ts)) + 44; x = W0 - 36 - w; size = c.fit(sc['title'], 38, x - 36 - 100, True)
        c.rect(36, 22, 92 + c.width(sc['title'], size, True), 92, PANEL, edge=ACC, w=3, r=35); c.text(64, 57, sc['title'], size, INK, 'lm', True); c.rect(x, 16, W0 - 36, 98, col, edge=(255, 255, 255), w=2, r=16); c.text(x + w/2, 41, nm, 28, (255, 255, 255), bold=True); c.text(x + w/2, 76, tx, ts, (255, 255, 255)); return c.done()
    def frame(s, t, last=None):
        """returns (key, RGB bytes or None if it looks like 'last')"""
        from PIL import Image
        S = s.tt['scenes']; i = max(q for q in range(len(S)) if q == 0 or S[q]['t0'] <= t); a = (t - S[i]['t0'])/.45 if i else 1.; k, f = s.plain(i, t); g = s.plain(i - 1, S[i]['t0'] - .001) if a < 1 else None
        cap = next((q for q in s.tt['caps'] if q[0] - .05 <= t < q[1] + .2), None) if s.job.get('captions', True) else None; end = ease((s.tt['total'] - t)/1.1); key = (k, None if a >= 1 else round(a, 2), cap and cap[:2], round(end, 2))
        if key == last: return key, None
        fr = f() if g is None else Image.blend(g[1](), f(), ease(a))
        if cap: s.caption(fr, cap)
        if end < 1: fr = Image.blend(Image.new('RGB', fr.size, BG), fr, end)
        return key, fr
    def caption(s, fr, cap):
        from PIL import Image
        def f():
            c = Canvas(s.k, ss=2); L = c.wrap(cap[2], 36, 1560); h = 46*len(L) + 22; m = max(c.width(l, 36) for l in L); c = Canvas(s.k, m + 68, h, bg=(0, 0, 0)); c.rect(0, 8, 7, h - 8, WHO[cap[3]])
            for j, l in enumerate(L): c.text(m/2 + 34, 34 + 46*j, l, 36, (255, 255, 255))
            g = Canvas(s.k, m + 68, h, bg=(0, 0, 0)); g.rect(0, 0, m + 68, h, (200, 200, 200), r=14); return c.done(), g.done().convert('L')
        im, al = s.once(('cap', cap[:2]), f); fr.paste(im, (int(round(s.W/2 - im.width/2)), int(round(996*s.k - im.height/2))), al)


# ============================================================================================ the film file
def find_ffmpeg():
    p = os.path.dirname(sys.executable)
    for c in (shutil.which('ffmpeg'), os.path.join(p, 'ffmpeg.exe'), os.path.join(p, 'Library', 'bin', 'ffmpeg.exe'), os.path.join(sys.prefix, 'Library', 'bin', 'ffmpeg.exe'), os.path.join(sys.prefix, 'bin', 'ffmpeg')):
        if c and os.path.isfile(c): return c
    try: import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: return None
class Avi(object):
    """A film file written with Pillow alone: each frame a JPEG picture, the sound uncompressed. A frame like the one before takes no room."""
    def __init__(s, path, W, H, fps, rate):
        s.f = open(path, 'wb'); s.W, s.H, s.fps, s.rate, s.ix, s.n, s.big = W, H, fps, rate, [], 0, 0; s.na = 0; s.f.write(s.header(0, 0, 0)); s.start = s.f.tell() - 4
    def header(s, riff, movi, na):
        ck = lambda i, d: i + struct.pack('<I', len(d)) + d; vh = ck(b'strh', b'vidsMJPG' + struct.pack('<IHHIIIIIIIIhhhh', 0, 0, 0, 0, 1, s.fps, 0, s.n, s.big, 0xffffffff, 0, 0, 0, s.W, s.H)); vf = ck(b'strf', struct.pack('<IiiHH4sIiiII', 40, s.W, s.H, 1, 24, b'MJPG', s.W*s.H*3, 0, 0, 0, 0))
        ah = ck(b'strh', b'auds\0\0\0\0' + struct.pack('<IHHIIIIIIIIhhhh', 0, 0, 0, 0, 2, s.rate*2, 0, na, s.rate, 0xffffffff, 2, 0, 0, 0, 0)); af = ck(b'strf', struct.pack('<HHIIHHH', 1, 1, s.rate, s.rate*2, 2, 16, 0))
        h = ck(b'avih', struct.pack('<14I', 1000000//s.fps, 0, 0, 0x10 | 0x100, s.n, 0, 2, s.big, s.W, s.H, 0, 0, 0, 0)); L = lambda k, d: ck(b'LIST', k + d); return b'RIFF' + struct.pack('<I', riff) + b'AVI ' + L(b'hdrl', h + L(b'strl', vh + vf) + L(b'strl', ah + af)) + b'LIST' + struct.pack('<I', movi) + b'movi'
    def put(s, tag, d, key=0): s.ix.append((tag, key, s.f.tell() - s.start, len(d))); s.f.write(tag + struct.pack('<I', len(d)) + d + (b'\0' if len(d) & 1 else b''))
    def add(s, jpg, pcm):
        s.put(b'00dc', jpg or b'', 0x10 if jpg else 0); s.n += 1; s.big = max(s.big, len(jpg or b'')); s.put(b'01wb', pcm, 0x10); s.na += len(pcm)//2
        if s.f.tell() > 2000000000: raise RuntimeError('the film is too long for this file type: install ffmpeg, or choose a shorter film')
    def close(s):
        e = s.f.tell(); d = b''.join(t + struct.pack('<III', k, o, n) for t, k, o, n in s.ix); s.f.write(b'idx1' + struct.pack('<I', len(d)) + d); z = s.f.tell(); s.f.seek(0); s.f.write(s.header(z - 8, e - s.start, s.na)); s.f.close()
_TR = r"""param([string]$In, [string]$Out, [int]$W, [int]$H)
$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]; $null = [Windows.Media.Transcoding.MediaTranscoder, Windows.Media.Transcoding, ContentType = WindowsRuntime]; $null = [Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media.MediaProperties, ContentType = WindowsRuntime]
$m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$op = ($m | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; $ap = ($m | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' })[0]
function Await($o, [Type]$t) { $k = $op.MakeGenericMethod($t).Invoke($null, @($o)); $k.Wait() | Out-Null; $k.Result }
$a = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($In)) ([Windows.Storage.StorageFile]); $d = Await ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync((Split-Path $Out))) ([Windows.Storage.StorageFolder])
$b = Await ($d.CreateFileAsync((Split-Path $Out -Leaf), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$p = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p); $p.Video.Width = $W; $p.Video.Height = $H; $p.Video.Bitrate = [uint32]($W * $H * 3); $p.Video.FrameRate.Numerator = 25; $p.Video.FrameRate.Denominator = 1
$t = New-Object Windows.Media.Transcoding.MediaTranscoder; $r = Await ($t.PrepareFileTranscodeAsync($a, $b, $p)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $r.CanTranscode) { throw "cannot transcode: $($r.FailureReason)" }
$k = $ap.MakeGenericMethod([double]).Invoke($null, @($r.TranscodeAsync())); $k.Wait() | Out-Null
"""
def _windows_mp4(avi, out, W, H):
    if os.name != 'nt': return False
    f = os.path.join(os.path.dirname(avi), 'mp4.ps1'); open(f, 'w', encoding='utf-8-sig').write(_TR); ps = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'); tmp = os.path.join(os.path.dirname(avi), 'film.mp4')
    try: r = subprocess.run([ps, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', f, '-In', avi, '-Out', tmp, '-W', str(W), '-H', str(H)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5400, **_NOWIN)
    except Exception as e: print(e); return False
    if r.returncode or not os.path.isfile(tmp) or os.path.getsize(tmp) < 10000: print('Windows encoder: ' + r.stderr[-500:]); return False
    shutil.move(tmp, out); return True
def write_srt(caps, path):
    z = lambda t: '%02d:%02d:%02d,%03d' % (t//3600, t//60 % 60, t % 60, t*1000 % 1000)
    with open(path, 'w', encoding='utf-8') as f: f.write(''.join('%d\n%s --> %s\n%s\n\n' % (i + 1, z(a), z(b), x) for i, (a, b, x, _) in enumerate(caps)))
def draw_piece(job, tt, work, i, a, b, art=None, tick=lambda g: None):
    """frames a to b (not included) -> piece<i>.mp4 (with ffmpeg) or piece<i>.jpg (JPEG pictures one after another, each with its length)"""
    import io
    W, H = job['size']; P = Painter(job, tt, (W, H), art); last, raw = None, b''
    if job['ffmpeg']:
        err = open(os.path.join(work, 'ffmpeg%d.txt' % i), 'wb')
        p = subprocess.Popen([job['ffmpeg'], '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-threads', '2', '-pix_fmt', 'yuv420p', os.path.join(work, 'piece%d.mp4' % i)], stdin=subprocess.PIPE, stderr=err, **_NOWIN)
        try:
            for g in range(a, b):
                last, fr = P.frame(g/float(FPS), last)
                if fr is not None: raw = fr.tobytes()
                p.stdin.write(raw); g % 5 or tick(g - a)
            p.stdin.close()
            if p.wait(): raise OSError()
        except OSError: raise RuntimeError('ffmpeg: ' + open(err.name, errors='replace').read()[-500:])
        finally: p.poll() is None and p.kill()
    else:
        with open(os.path.join(work, 'piece%d.jpg' % i), 'wb') as f:
            for g in range(a, b):
                last, fr = P.frame(g/float(FPS), last); q = io.BytesIO(); fr is not None and fr.save(q, 'JPEG', quality=88); q = q.getvalue(); f.write(struct.pack('<I', len(q)) + q); g % 5 or tick(g - a)
    tick(b - a)
def make_film(job, work, art=None, log=print, progress=lambda p, t: None, stop=lambda: False):
    """job (from gather) -> the film. Returns dict(path, srt, seconds, voices)"""
    W, H = job['size']; out = job['out']; tt = timetable(job['scenes'], job['minutes'] and job['minutes']*60., work, log, progress); rate, total = tt['rate'], tt['total']; n = int(math.ceil(total*FPS)); snd = tt.pop('audio')
    if job.get('music'):
        k = rate//2; loud = (np.convolve((np.abs(snd[::200]) > .012).astype(np.float32), np.ones(max(1, k//200)), 'same') > .5).astype(np.float32); soft = np.convolve(loud, np.ones(max(1, 2*k//200))/max(1, 2*k//200), 'same')
        for a in range(0, len(snd), rate*30): b = min(len(snd), a + rate*30); e = np.interp(np.arange(a, b)/200., np.arange(len(soft)), soft); t = np.arange(a, b)/rate; snd[a:b] += _pad(b - a, rate, a)*(.055 - .032*e)*np.clip(t/3, 0, 1)*np.clip((total - t)/3.5, 0, 1)
    pcm = (np.clip(snd, -1, 1)*32767).astype('<i2'); wav = os.path.join(work, 'sound.wav'); ff = job['ffmpeg'] = None if job.get('no_ffmpeg') else find_ffmpeg(); ff or log('ffmpeg is not installed: using the slower built-in way.')
    with wave.open(wav, 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    me = os.path.join(work, 'lro_film.py'); m = max(1, min(3, (os.cpu_count() or 2)//2, n//200)) if os.path.isfile(me) else 1; m = job.get('pieces') or m; cut = np.linspace(0, n, m + 1).astype(int); far = [0]*m; t_ = time.time()
    def show():
        if stop(): raise KeyboardInterrupt('stopped')
        g = sum(far); e = time.time() - t_; progress(15 + 80.*g/n, 'drawing the pictures: %d%%%s' % (100*g/n, ', about %s left' % span(max(5, 5*round(e/g*(n - g)/5))) if g > 200 and e > 8 else ''))
    if m == 1:
        def tick(g): far[0] = int(g); show()
        draw_piece(job, tt, work, 0, 0, n, art, tick)
    else:
        with open(os.path.join(work, 'draw.pkl'), 'wb') as f: pickle.dump((dict(job, scenes=None), tt), f, 4)
        P = [subprocess.Popen([sys.executable, '-u', me, '--piece', work, str(i), str(cut[i]), str(cut[i + 1])], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace', **_NOWIN) for i in range(m)]; bad = []
        def read(i):
            for l in P[i].stdout:
                if l.startswith('@G '): far[i] = int(l[3:])
                elif l.strip(): bad.append(l.rstrip()); log(l.rstrip())
        T = [threading.Thread(target=read, args=(i,), daemon=True) for i in range(m)]; [q.start() for q in T]
        try:
            while any(p.poll() is None for p in P):
                time.sleep(.3); show()
                if any(p.poll() for p in P): break
            [q.join(5) for q in T]
            if any(p.poll() for p in P): raise RuntimeError('drawing the pictures failed: ' + ' / '.join(bad[-3:]))
        finally: [p.kill() for p in P if p.poll() is None]; [p.wait() for p in P]
    progress(96, 'joining picture and sound')
    if ff:
        with open(os.path.join(work, 'list.txt'), 'w') as f: f.write(''.join("file 'piece%d.mp4'\n" % i for i in range(m)))
        tmp = os.path.join(work, 'film.mp4'); q = subprocess.run([ff, '-y', '-loglevel', 'error', '-f', 'concat', '-i', 'list.txt', '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
             '-metadata', 'title=%s - %s' % (job['name'], job['subtitle']), '-metadata', 'comment=Made with %s %s, LRO Film Maker %s. Amateur-produced BETA, no guarantees. Synthesised voices.' % (job['name'], job['version'], VERSION), tmp], cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, **_NOWIN)
        if q.returncode: raise RuntimeError('ffmpeg: ' + q.stderr[-500:])
        shutil.move(tmp, out)
    else:
        tmp = os.path.join(work, 'film.avi'); avi = Avi(tmp, W, H, FPS, rate); g = 0
        for i in range(m):
            with open(os.path.join(work, 'piece%d.jpg' % i), 'rb') as f:
                while True:
                    k = f.read(4)
                    if len(k) < 4: break
                    avi.add(f.read(struct.unpack('<I', k)[0]), pcm[int(g*rate/FPS):int((g + 1)*rate/FPS)].tobytes()); g += 1
        avi.close(); progress(97, 'Windows is making the .mp4 file' if os.name == 'nt' else 'finishing')
        if not _windows_mp4(tmp, out, W, H): out = os.path.splitext(out)[0] + '.avi'; shutil.move(tmp, out)
    srt = os.path.splitext(out)[0] + '.srt'; write_srt(tt['caps'], srt); progress(100, 'finished'); return dict(path=out, srt=srt, seconds=total, voices=tt['voices'])


# ============================================================================================ from a pack to a job
def gather(win, pack, kind, minutes=5, out=None, size=(1280, 720), captions=True, music=True, log=print, pictures=True):
    """runs in the program's own thread: reads the pack, measures the data and takes the pictures. pictures=False: the words only"""
    P = pack; me = _Me(); must = lambda s, c: dict(s, must=True, card=c); T = P['tour'](win) if callable(P['tour']) else list(P['tour']); R = []
    if kind != 'tour':
        if not P.get('results'): raise NoData('This program has no results to show.')
        R = [s for s in (P['results'](win) if callable(P['results']) else P['results']) if s]
        if not R: raise NoData(P.get('hint') or 'Load some data first.')
    o, e = P.get('opening', {}), P.get('closing', {}); first = lambda L: next((s['show'] for s in L if s['show'] and s['show']['kind'] not in ('cards', 'facts')), None); S = {'tour': T, 'results': R, 'both': T + R}[kind]
    op = o.get(kind) or o.get('tour') or [(1, 'This is %s, from Lichfield Radio Observatory.' % P['name'])]; cl = e.get(kind) or e.get('tour') or [(1, '%s is amateur-made software, and always a beta. Check what it tells you before you rely on it. Thank you for watching.' % P['name'])]
    a = scene('', ('PROG', ''), P.get('title_picture') or first(S), op); z = scene('', ('PROG', ''), P.get('end_picture') or first(S[::-1]), cl)
    if kind == 'both':                                                               # half the time for each part
        lim = None if minutes is None else minutes*60. - _cost(a, range(len(op))) - _cost(z, range(len(cl))) - LEAD - TAIL
        if lim is not None:
            ct, cr = choose(T, None)[1], choose(R, None)[1]; h = lim/2.; bt, br = (h, h) if min(ct, cr) >= h else (ct, lim - ct) if ct < cr else (lim - cr, cr)
            def cut(L, b): p, _ = choose(L, b*1.06 + LEAD + TAIL); return [dict(s, say=_keep(s['say'], q)) for s, q in zip(L, p) if q]
            T, R = cut(T, bt), cut(R, br)
        br = P.get('bridge') or [(1, 'So much for the program. Now for the data itself.')]
        if R: R[0] = dict(R[0], say=[tuple(br[0][:2])] + list(R[0]['say']))
        S = T + R
    S = [must(a, 'title')] + S + [must(z, 'end')]; pick, est = choose(S, None if minutes is None else minutes*60*1.06); full = choose(S, None)[1]
    if pictures:
        live = any(p and p['kind'] == 'live' for s in S for p in [s['show']] + [x[2] for x in s['say'] if len(x) > 2]); small = _roomy(win) if live else lambda: None
        try:
            live and _settle(win)
            for s, js in zip(S, pick):                                               # a picture for every line that may be used
                if js or s.get('must'):
                    s['show'] = _resolve(s['show'], win, log); s['say'] = [x if len(x) < 3 or j not in js else (x[0], x[1], _resolve(x[2], win, log)) for j, x in enumerate(s['say'])]
        finally: small()
    for s, js in zip(S, pick): s['say'] = [x if len(x) < 3 or (x[2] and x[2]['kind'] != 'live') else x[:2] for x in s['say']]; s['show'] = s['show'] if not s['show'] or s['show']['kind'] != 'live' else None
    for s, js in zip(S, pick):                                                       # the job need not carry the pictures of unused lines
        s['say'] = [x if j in js else x[:2] for j, x in enumerate(s['say'])]
    sub = {'tour': P.get('tagline') or 'A tour of the program', 'results': 'Results from the loaded data', 'both': 'The program, and its results'}[kind]
    return dict(name=P['name'], version=P['version'], subtitle=(P.get('subtitles') or {}).get(kind, sub), when='Film made on %s' % day(time.time() - time.altzone if time.localtime().tm_isdst else time.time() - time.timezone), credits=P.get('credits', ''), kind=kind, scenes=S, pick=pick, est=est, full=full, minutes=minutes, out=out, size=tuple(size), captions=captions, music=music)
def _keep(say, js):
    out = []
    for j in js: out.append(say[j])
    return out
class _Me(object): pass
def words(job):
    """the words of a job as text, scene by scene"""
    out = ['%s %s - %s' % (job['name'], job['version'], job['subtitle']), 'About %s.' % span(job['est']), '']; T = _turns(job['scenes'], job['pick']); last = None; who = None
    for s, j, w, q in T:
        if s is not last: out += ['', '[%s]' % (s['title'] or ('Title' if s.get('card') == 'title' else 'Closing card'))]; last = s; who = None
        if w != who: out.append(('Female voice: ' if w == 'f' else 'Male voice: ') + q); who = w
        else: out[-1] += ' ' + q
    return '\n'.join(out)
def sheet(job, path, size=(1280, 720), art=None, at=(.35, .9), cols=4):
    """for checking: pictures of every part of the film in one image, without voices. Returns the number of pictures"""
    from PIL import Image
    S, t = [], 0.; caps = []
    for s, js in zip(job['scenes'], job['pick']):
        if not js: continue
        seg, t0 = ([(t, s['show'])] if s['show'] else []), t
        for j in js:
            x = s['say'][j]; d = seconds(x[1]); q = x[1].lstrip('+')
            if len(x) > 2: seg = seg[:-1] if seg and t - seg[-1][0] < 1.2 else seg; seg.append((t0 if not seg else t, x[2]))
            for c in sentences(q): e = seconds(c); caps += _captions(c, t, t + e, 'f'); t += e
        S.append(dict(title=s['title'], badge=s['badge'], card=s.get('card'), t0=t0, t1=t + .8, seg=seg or [(t0, None)])); t += .8
    P = Painter(job, dict(scenes=S, caps=caps, total=t + 9, voices=('female', 'male')), size, art); T = [a + (b - a)*q for s in S for a, b in zip([g[0] for g in s['seg']], [g[0] for g in s['seg']][1:] + [s['t1']]) for q in at]; w, h = size[0]//2, size[1]//2; rows = -(-len(T)//cols); im = Image.new('RGB', (cols*w, rows*h))
    for i, x in enumerate(T): im.paste(P.frame(x)[1].resize((w, h), Image.LANCZOS), (i % cols*w, i//cols*h))
    im.save(path); return len(T)
def _load(source, name):
    import types
    m = types.ModuleType(name); m.__dict__['_SOURCE'] = source; exec(compile(source, name + '.py', 'exec'), m.__dict__); return m
def _source(m):
    """the text of a module: its own copy, or its file"""
    if m is None: return ''
    d = m if isinstance(m, dict) else m.__dict__
    if d.get('_SOURCE'): return d['_SOURCE']
    f = d.get('__file__')
    if f and os.path.isfile(f) and f.endswith('.py'):
        s = open(f, encoding='utf-8').read()
        if m is not globals() or 'def make_film(' in s: return s
    return ''


# ============================================================================================ the worker process
class Run(object):
    """one film being made: starts the second process and reports how far it is"""
    def __init__(s, job, pack_source='', here=None):
        s.work = tempfile.mkdtemp(prefix='lro_film_'); s.pct, s.text, s.result, s.error, s.notes, s.over = 0., 'starting', None, None, [], False; s.stopfile = os.path.join(s.work, 'stop'); src = _source(globals() if here is None else here); s.p = None
        exe = sys.executable; exe = exe if exe and 'python' in os.path.basename(exe).lower() else None
        if exe and src:
            with open(os.path.join(s.work, 'job.pkl'), 'wb') as f: pickle.dump(job, f, 4)
            for n, t in (('lro_film.py', src), ('film_art.py', pack_source)): open(os.path.join(s.work, n), 'w', encoding='utf-8').write(t)
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1'); q = os.path.join(os.path.dirname(exe), 'python.exe'); exe = q if os.path.basename(exe).lower() == 'pythonw.exe' and os.path.isfile(q) else exe
            s.p = subprocess.Popen([exe, '-u', os.path.join(s.work, 'lro_film.py'), '--job', s.work], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=s.work, encoding='utf-8', errors='replace', **_NOWIN)
            threading.Thread(target=s.read, daemon=True).start()
        else:
            art = _load(pack_source, 'film_art') if pack_source else None; threading.Thread(target=s.inside, args=(job, art), daemon=True).start()
    def read(s):
        for l in s.p.stdout:
            l = l.rstrip()
            if l.startswith('@P '): a, b = l[3:].split(' ', 1); s.pct, s.text = float(a), b
            elif l.startswith('@R '): s.result = json.loads(l[3:])
            elif l.startswith('@E '): s.error = l[3:]
            elif l: s.notes.append(l)
        s.p.wait()
        if not s.result and not s.error: s.error = 'stopped' if os.path.exists(s.stopfile) else 'the film maker ended without a film: ' + ' / '.join(s.notes[-3:])
        s.finish()
    def inside(s, job, art):
        def pr(a, b): s.pct, s.text = a, b
        try: s.result = make_film(job, s.work, art, s.notes.append, pr, lambda: os.path.exists(s.stopfile))
        except BaseException as e: s.error = str(e) or type(e).__name__
        s.finish()
    def finish(s):
        for _ in range(24):                                                          # after a stop, ffmpeg needs a moment to let go of its files
            shutil.rmtree(s.work, ignore_errors=True)
            if not os.path.exists(s.work): break
            if s.error: s.over = True
            time.sleep(.5)
        s.over = True
    def stop(s):
        try: open(s.stopfile, 'w').close()
        except Exception: pass
def _worker(work):
    def say(t): sys.stdout.write(t + '\n'); sys.stdout.flush()
    last = [0.]
    def progress(p, t):
        if time.time() - last[0] > .25 or p >= 100: last[0] = time.time(); say('@P %.1f %s' % (p, t))
    try:
        job = pickle.load(open(os.path.join(work, 'job.pkl'), 'rb')); f = os.path.join(work, 'film_art.py'); art = _load(open(f, encoding='utf-8').read(), 'film_art') if os.path.getsize(f) else None
        say('@R ' + json.dumps(make_film(job, work, art, say, progress, lambda: os.path.exists(os.path.join(work, 'stop')))))
    except KeyboardInterrupt: say('@E stopped')
    except BaseException as e: traceback.print_exc(); say('@E ' + (str(e) or type(e).__name__).replace('\n', ' '))


# ============================================================================================ the window (Qt or Tk)
BUTTON = 'Make a film…'
ABOUT = 'The film is made on this computer; nothing is sent anywhere. It shows the program as it is on the screen now, with any file names that are visible.'
def _safe(f):
    """a fault in the film maker must never stop the program (PyQt ends the program when a button's function fails)"""
    def g(*a):
        try: return f(*a)
        except Exception: traceback.print_exc()
    return g
class _Ask(object):
    """what both windows share"""
    def prepare(s, win, pack, src): s.win, s.pack, s.src, s.run = win, pack, src, None
    def file(s, kind):
        d = os.path.join(os.path.expanduser('~'), 'Videos'); d = d if os.path.isdir(d) else os.path.expanduser('~'); n = re.sub(r'\W+', '_', s.pack['name']).strip('_'); return os.path.join(d, '%s_%s_film_%s.mp4' % (n, {'tour': 'tour', 'results': 'results', 'both': 'tour_and_results'}[kind], time.strftime('%d%m%y_%H%M')))
    def job(s, pictures): k, m, o, z, c, u = s.choice(); return gather(s.win, s.pack, k, m, o, z, c, u, print, pictures)
    def begin(s):
        if s.run and not s.run.over: s.run.stop(); s.say('stopping…'); return
        try: o = s.choice()[2]; assert os.path.isdir(os.path.dirname(o) or '.'), 'The folder does not exist: ' + os.path.dirname(o); j = s.job(True)
        except NoData as e: s.tell(str(e)); return
        except Exception as e: traceback.print_exc(); s.tell('The film could not be prepared: %s' % e); return
        s.run = Run(j, s.src); s.busy(True); s.poll()
    def read(s):
        try: j = s.job(False); s.show_words(words(j), j)
        except NoData as e: s.tell(str(e))
        except Exception as e: traceback.print_exc(); s.tell('%s' % e)
    def poll(s):
        r = s.run; s.bar(r.pct); s.say(r.text)
        if not r.over: s.later(300, s.poll); return
        s.busy(False)
        if r.result: s.done_file = r.result['path']; s.bar(100); s.say('Finished: %s (%d:%02d)%s' % (r.result['path'], r.result['seconds']//60, r.result['seconds'] % 60, '' if r.result['voices'] else ' - captions only, no voice was found')); s.finished()
        elif r.error == 'stopped': s.bar(0); s.say('Stopped. No film was saved.')
        else: s.bar(0); s.say('No film was made.'); s.tell('The film could not be made.\n\n' + str(r.error))
    def open_file(s, folder=False):
        f = getattr(s, 'done_file', None)
        if f:
            f = os.path.dirname(f) if folder else f
            try: os.startfile(f) if os.name == 'nt' else subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', f])
            except Exception as e: s.tell(str(e))
    def lengths(s): return ['About %d minutes' % m for m in LENGTHS] + ['Everything there is to say']
    def estimate(s, kind, minutes):
        """a line under the choices: how long the film will really be"""
        try: j = gather(s.win, s.pack, kind, minutes, pictures=False)
        except NoData as e: return str(e)
        except Exception as e: return 'This choice does not work at present: %s' % e
        m = j['est']/60.; return 'The film will be about %s long%s.' % (span(round(j['est']/15.)*15), '' if minutes is None or m > minutes*.85 else ': that is all there is to say')
def _qt_ask(win, pack, src):
    C, G, Q = _qt()
    class Dlg(Q.QDialog, _Ask):
        def __init__(s):
            Q.QDialog.__init__(s, win); s.prepare(win, pack, src); s.setWindowTitle('Make a film - %s' % pack['name']); v = Q.QVBoxLayout(s); s.kinds = []; g = Q.QGroupBox('Which film?'); h = Q.QVBoxLayout(g)
            for k, t in KINDS: b = Q.QRadioButton(t); b.setChecked(k == 'tour'); b.toggled.connect(_safe(lambda on: on and s.changed())); h.addWidget(b); s.kinds.append((k, b))
            v.addWidget(g); f = Q.QFormLayout(); s.len = Q.QComboBox(); s.len.addItems(s.lengths()); s.len.setCurrentIndex(1); f.addRow('Length', s.len); s.est = Q.QLabel(''); s.est.setWordWrap(True); f.addRow('', s.est)
            s.sz = Q.QComboBox(); s.sz.addItems(['1280 x 720 (quicker)', '1920 x 1080 (full HD)']); f.addRow('Picture', s.sz); f.addRow('Voices', Q.QLabel('Two synthesised voices, a woman and a man, take turns')); s.cap = Q.QCheckBox('Captions in the picture'); s.cap.setChecked(True); s.mus = Q.QCheckBox('Quiet background music'); s.mus.setChecked(True); f.addRow('', s.cap); f.addRow('', s.mus)
            r = Q.QHBoxLayout(); s.path = Q.QLineEdit(s.file('tour')); s.path.setMinimumWidth(420); b = Q.QPushButton('Choose…'); b.clicked.connect(_safe(lambda _=0: s.browse())); r.addWidget(s.path); r.addWidget(b); f.addRow('Save as', r); v.addLayout(f)
            t = (pack.get('hint') + '\n' if pack.get('hint') else '') + ABOUT; l = Q.QLabel(t); l.setWordWrap(True); v.addWidget(l); s.pb = Q.QProgressBar(); s.pb.setRange(0, 100); s.msg = Q.QLabel(''); s.msg.setWordWrap(True); v.addWidget(s.pb); v.addWidget(s.msg); r = Q.QHBoxLayout()
            s.go = Q.QPushButton('Make the film'); s.wd = Q.QPushButton('Read the words'); s.op = Q.QPushButton('Watch it'); s.of = Q.QPushButton('Open the folder'); cl = Q.QPushButton('Close')
            for b, fn in ((s.go, s.begin), (s.wd, s.read), (s.op, lambda: s.open_file()), (s.of, lambda: s.open_file(True)), (cl, s.close)): b.clicked.connect(_safe(lambda _=0, fn=fn: fn())); b.setAutoDefault(False); r.addWidget(b)
            s.op.setEnabled(False); s.of.setEnabled(False); v.addLayout(r); s.len.currentIndexChanged.connect(_safe(lambda _: s.changed())); s.changed()
        def kind(s): return next(k for k, b in s.kinds if b.isChecked())
        def minutes(s): i = s.len.currentIndex(); return LENGTHS[i] if i < len(LENGTHS) else None
        def choice(s): return s.kind(), s.minutes(), str(s.path.text()), ((1280, 720), (1920, 1080))[s.sz.currentIndex()], s.cap.isChecked(), s.mus.isChecked()
        def changed(s): s.est.setText(s.estimate(s.kind(), s.minutes())); d = os.path.dirname(str(s.path.text())); s.path.setText(os.path.join(d, os.path.basename(s.file(s.kind()))))
        def browse(s): q = Q.QFileDialog.getSaveFileName(s, 'Save the film as', str(s.path.text()), 'Film (*.mp4)'); q = q[0] if isinstance(q, tuple) else q; q and s.path.setText(str(q))
        def bar(s, p): s.pb.setValue(int(p))
        def say(s, t): s.msg.setText(t)
        def later(s, ms, f): C.QTimer.singleShot(ms, _safe(f))
        def busy(s, on): s.go.setText('Stop' if on else 'Make the film'); [b.setEnabled(not on) for _, b in s.kinds]; [w.setEnabled(not on) for w in (s.len, s.sz, s.path, s.wd)]
        def finished(s): s.op.setEnabled(True); s.of.setEnabled(True)
        def tell(s, t): Q.QMessageBox.information(s, 'Make a film', t)
        def show_words(s, t, j):
            d = Q.QDialog(s); d.setWindowTitle('The words of the film'); v = Q.QVBoxLayout(d); e = Q.QPlainTextEdit(t); e.setReadOnly(True); v.addWidget(e); b = Q.QPushButton('Close'); b.clicked.connect(d.accept); v.addWidget(b); d.resize(760, 620); d.show(); s._w = d
        def closeEvent(s, e): s.run and not s.run.over and s.run.stop(); e.accept()
    return Dlg()
def _tk_ask(win, pack, src):
    import tkinter as tk; from tkinter import ttk, filedialog, messagebox
    class Dlg(_Ask):
        def __init__(s):
            s.prepare(win, pack, src); w = s.w = tk.Toplevel(win); w.title('Make a film - %s' % pack['name']); w.transient(win.winfo_toplevel()); w.resizable(False, False); f = ttk.Frame(w, padding=12); f.pack(fill='both', expand=True); s.k = tk.StringVar(w, 'tour'); g = ttk.LabelFrame(f, text='Which film?', padding=6); g.grid(row=0, column=0, columnspan=3, sticky='ew'); s.off = []
            for k, t in KINDS: b = ttk.Radiobutton(g, text=t, variable=s.k, value=k, command=s.changed); b.pack(anchor='w'); s.off.append(b)
            L = lambda r, t: ttk.Label(f, text=t).grid(row=r, column=0, sticky='nw', pady=3); L(1, 'Length'); s.len = ttk.Combobox(f, values=s.lengths(), state='readonly', width=30); s.len.current(1); s.len.grid(row=1, column=1, sticky='w'); s.len.bind('<<ComboboxSelected>>', lambda e: s.changed()); s.est = ttk.Label(f, text='', wraplength=460); s.est.grid(row=2, column=1, columnspan=2, sticky='w')
            L(3, 'Picture'); s.size = ttk.Combobox(f, values=['1280 x 720 (quicker)', '1920 x 1080 (full HD)'], state='readonly', width=30); s.size.current(0); s.size.grid(row=3, column=1, sticky='w'); L(4, 'Voices'); ttk.Label(f, text='Two synthesised voices, a woman and a man, take turns').grid(row=4, column=1, columnspan=2, sticky='w')
            s.cap = tk.BooleanVar(w, True); s.mus = tk.BooleanVar(w, True); ttk.Checkbutton(f, text='Captions in the picture', variable=s.cap).grid(row=5, column=1, sticky='w'); ttk.Checkbutton(f, text='Quiet background music', variable=s.mus).grid(row=6, column=1, sticky='w'); L(7, 'Save as'); s.path = tk.StringVar(w, s.file('tour')); e = ttk.Entry(f, textvariable=s.path, width=62); e.grid(row=7, column=1, sticky='ew'); ttk.Button(f, text='Choose…', command=s.browse).grid(row=7, column=2)
            ttk.Label(f, text=(pack.get('hint') + '\n' if pack.get('hint') else '') + ABOUT, wraplength=560).grid(row=8, column=0, columnspan=3, sticky='w', pady=6); s.pb = ttk.Progressbar(f, maximum=100, length=560); s.pb.grid(row=9, column=0, columnspan=3, sticky='ew'); s.msg = ttk.Label(f, text='', wraplength=560); s.msg.grid(row=10, column=0, columnspan=3, sticky='w'); r = ttk.Frame(f); r.grid(row=11, column=0, columnspan=3, pady=(8, 0)); B = []
            for t, fn in (('Make the film', s.begin), ('Read the words', s.read), ('Watch it', s.open_file), ('Open the folder', lambda: s.open_file(True)), ('Close', s.close)): b = ttk.Button(r, text=t, command=fn); b.pack(side='left', padx=3); B.append(b)
            s.go, s.wd, s.op, s.of = B[:4]; s.op.state(['disabled']); s.of.state(['disabled']); s.off += [s.len, s.size, e, s.wd]; w.protocol('WM_DELETE_WINDOW', s.close); s.changed()
        def minutes(s): i = s.len.current(); return LENGTHS[i] if i < len(LENGTHS) else None
        def choice(s): return s.k.get(), s.minutes(), s.path.get(), ((1280, 720), (1920, 1080))[s.size.current()], s.cap.get(), s.mus.get()
        def changed(s): s.est.config(text=s.estimate(s.k.get(), s.minutes())); s.path.set(os.path.join(os.path.dirname(s.path.get()), os.path.basename(s.file(s.k.get()))))
        def browse(s): q = filedialog.asksaveasfilename(parent=s.w, title='Save the film as', initialdir=os.path.dirname(s.path.get()), initialfile=os.path.basename(s.path.get()), defaultextension='.mp4', filetypes=[('Film', '*.mp4')]); q and s.path.set(q)
        def alive(s):
            try: return bool(s.w.winfo_exists())
            except Exception: return False
        def bar(s, p): s.alive() and s.pb.config(value=p)
        def say(s, t): s.alive() and s.msg.config(text=t)
        def later(s, ms, f): s.alive() and s.w.after(ms, f)
        def busy(s, on):
            if s.alive(): s.go.config(text='Stop' if on else 'Make the film'); [b.state(['disabled' if on else '!disabled']) for b in s.off]; [b.state(['readonly']) for b in (s.len, s.size) if not on]
        def finished(s): s.op.state(['!disabled']); s.of.state(['!disabled'])
        def tell(s, t): messagebox.showinfo('Make a film', t, parent=s.w)
        def show_words(s, t, j): d = tk.Toplevel(s.w); d.title('The words of the film'); x = tk.Text(d, wrap='word', width=96, height=34); b = ttk.Scrollbar(d, command=x.yview); x.config(yscrollcommand=b.set); b.pack(side='right', fill='y'); x.pack(fill='both', expand=True); x.insert('1.0', t); x.config(state='disabled')
        def close(s): s.run and not s.run.over and s.run.stop(); s.w.destroy()
    return Dlg()
def ask(win, pack, src=''):
    """opens the window 'Make a film'"""
    if is_tk(win): win._lro_film = _tk_ask(win, pack, src); return win._lro_film
    d = _qt_ask(win, pack, src); d.setAttribute(getattr(_qt()[0].Qt, 'WA_DeleteOnClose', None) or _qt()[0].Qt.WidgetAttribute.WA_DeleteOnClose, False); d.show(); win._lro_film = d; return d
def _qt_button(win, near, click):
    C, G, Q = _qt(); b = Q.QPushButton(BUTTON); b.setToolTip('A narrated film: a tour of the program, the results of your data, or both'); b.setObjectName('lro_film_button'); b.clicked.connect(lambda _=0: click())
    for w in near or ():                                                             # beside a button that the program already has
        for q in children(win):
            if isinstance(q, Q.QAbstractButton) and w.lower() in str(q.text()).lower() and q.parentWidget() is not None and q.parentWidget().layout() is not None:
                todo = [q.parentWidget().layout()]
                while todo:
                    l = todo.pop()
                    for i in range(l.count()):
                        it = l.itemAt(i)
                        if it.widget() is q and isinstance(l, Q.QHBoxLayout): l.insertWidget(i + 1, b); return b
                        if it.layout() is not None: todo.append(it.layout())
    if hasattr(win, 'menuBar') and hasattr(win, 'centralWidget') and win.menuBar() is not None and win.menuBar().actions():
        m = win.menuBar().addMenu('Film'); a = m.addAction(BUTTON); a.triggered.connect(lambda _=0: click()); b.deleteLater(); return a
    l = win.layout() if not hasattr(win, 'centralWidget') else (win.centralWidget().layout() if win.centralWidget() else None)
    if isinstance(l, Q.QVBoxLayout): r = Q.QHBoxLayout(); r.addStretch(1); r.addWidget(b); r.setContentsMargins(0, 0, 6, 0); l.insertLayout(0, r); return b
    b.setParent(win); b.adjustSize(); b.move(max(0, win.width() - b.width() - 24), 2); b.show(); b.raise_(); return b
def _tk_button(win, near, click):
    import tkinter as tk; from tkinter import ttk
    top = win.winfo_toplevel()
    for w in near or ():
        for q in children(win):
            try: t = str(q.cget('text'))
            except Exception: continue
            if w.lower() in t.lower() and 'Button' in type(q).__name__:
                b = ttk.Button(q.master, text=BUTTON, command=click) if type(q).__module__.endswith('ttk') else tk.Button(q.master, text=BUTTON, command=click); g = q.winfo_manager()
                if g == 'pack': i = q.pack_info(); b.pack(after=q, side=i['side'], padx=i['padx'], pady=i['pady'], fill=i['fill']); return b
                if g == 'grid':
                    i = q.grid_info(); used = set((int(c.grid_info()['row']), int(c.grid_info()['column'])) for c in q.master.grid_slaves()); r, k = int(i['row']), int(i['column']) + int(i.get('columnspan', 1))
                    while (r, k) in used: k += 1
                    b.grid(row=r, column=k, padx=i['padx'], pady=i['pady'], sticky=i['sticky']); return b
                b.destroy()
    m = top.nametowidget(top['menu']) if top['menu'] else None
    if m is not None: s = tk.Menu(m, tearoff=0); s.add_command(label=BUTTON, command=click); m.add_cascade(label='Film', menu=s); return s
    b = ttk.Button(top, text=BUTTON, command=click); b.place(relx=1., x=-8, y=4, anchor='ne'); b.lift(); return b
def attach(win, pack_module, near=('Manual', 'Help', 'About')):
    """adds the button to a running program. win: its main window (Qt or Tk), pack_module: the module with pack(L). A fault here never stops the program."""
    me = _here()
    def go():
        try:
            d = pack_module if isinstance(pack_module, dict) else pack_module.__dict__; P = d['pack'](me); src = _source(pack_module); f = P.get('button')
            click = _safe(lambda: ask(win, P, src))
            b = f(win, click) if f else (_tk_button if is_tk(win) else _qt_button)(win, P.get('near', near), click); win._lro_film_button, win._lro_film_parts = b, (me, d, P)
            if is_tk(win): win.winfo_toplevel().bind('<Control-Shift-F>', lambda e: click(), add='+')
        except Exception as e: print('LRO Film Maker could not add its button: %s' % e); traceback.print_exc()
    if is_tk(win): win.after(400, go)
    else: _qt()[0].QTimer.singleShot(700, _safe(go))
def _here():
    """this module as an object, also where a program holds it without registering it"""
    g = globals(); m = sys.modules.get(g.get('__name__'))
    if m is not None and m.__dict__ is g: return m
    q = _Me(); q.__dict__ = g; return q


def _piece(work, i, a, b):
    job, tt = pickle.load(open(os.path.join(work, 'draw.pkl'), 'rb')); f = os.path.join(work, 'film_art.py'); art = _load(open(f, encoding='utf-8').read(), 'film_art') if os.path.getsize(f) else None; last = [0.]
    def tick(g):
        if time.time() - last[0] > .5 or g == b - a: last[0] = time.time(); sys.stdout.write('@G %d\n' % g); sys.stdout.flush()
    draw_piece(job, tt, work, i, a, b, art, tick)
if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[1] == '--piece': _piece(sys.argv[2], *map(int, sys.argv[3:]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--job': _worker(sys.argv[2])
    else: print(__doc__)
