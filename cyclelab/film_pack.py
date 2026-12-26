# -*- coding: utf-8 -*-
# art: climate_cycles, network
def art_climate_cycles(L, c, u, t, d):
    """the shape of the Earth's orbit and the tilt of its axis change slowly; the sediment on the sea floor keeps the record"""
    T = u*400.; e = .03 + .028*math.sin(2*math.pi*T/100.); i = 23.3 + 1.1*math.sin(2*math.pi*T/41.); x, y = 470, 330; A = 300; ex = e*8; c.ellipse(x, y, A, A*math.sqrt(max(.2, 1 - ex*ex))*.62, None, 200, L.GRID, 3); fx = x + A*ex*.8; c.glow(fx, y, 80, L.ACC, 140); c.circle(fx, y, 27, (255, 220, 120)); a = t*1.1; X, Y = x + A*math.cos(a), y + A*math.sqrt(max(.2, 1 - ex*ex))*.62*math.sin(a); c.circle(X, Y, 25, (70, 130, 200)); q = math.radians(i*1.); c.line([(X - 46*math.sin(q), Y + 46*math.cos(q)), (X + 46*math.sin(q), Y - 46*math.cos(q))], L.INK, 4)
    c.text(x, 620, 'orbit: eccentricity %.3f (drawn 8 times too strong)' % e, 27, L.INK); c.text(x, 660, 'tilt of the axis: %.1f degrees' % i, 27, L.INK); c.text(x, 712, '%d thousand years pass' % T, 34, L.ACC, bold=True); n = max(1, int(T/4)); f = lambda k: .5 + .28*np.sin(2*np.pi*k*4/100.) + .2*np.sin(2*np.pi*k*4/41.)
    c.rect(1010, 90, 1270, 740, (14, 40, 80)); h = 6.; [c.rect(1010, 740 - h*(k + 1), 1270, 740 - h*k, L.mix((70, 56, 44), (226, 208, 170), float(f(k)))) for k in range(n)]; c.rect(1010, 90, 1270, 740, None, edge=L.INK, w=3); c.text(1140, 768, 'mud on the sea floor', 27, L.INK); _a_plot(L, c, 1390, 90, 1780, 740, 'colour of the mud', 'depth'); k = np.arange(n); c.line(list(zip(1390 + 390*f(k), 740 - h*(k + .5))), L.COL[2], 5)

def art_network(L, c, u, t, d):
    """a small neural network: signals pass through it, and its error falls as it learns"""
    N = d.get('layers', [5, 8, 8, 4]); xs = np.linspace(180, 1080, len(N)); r = np.random.default_rng(7); P = [[(x, 400 + (i - (n - 1)/2.)*min(74, 560./n)) for i in range(n)] for x, n in zip(xs, N)]; q = (t*.55) % 1*(len(N))
    for a, (A, B) in enumerate(zip(P, P[1:])):
        for i, p in enumerate(A):
            for j, o in enumerate(B):
                w = r.normal() + 1.5*u*(r.random() - .5); f = max(0, 1 - abs(q - a - .5)*1.6); c.line([p, o], L.COL[0] if w > 0 else L.COL[3], 1 + 1.6*abs(w), 45 + 110*f)
                if f > 0 and (i*7 + j) % 5 == 0: k = min(max(q - a, 0), 1); c.circle(p[0] + (o[0] - p[0])*k, p[1] + (o[1] - p[1])*k, 6, L.ACC, 230*f)
    for a, A in enumerate(P):
        for i, p in enumerate(A): f = max(0, 1 - abs(q - a)*1.5)*(.5 + .5*math.sin(i*2.1 + int(t)*1.3)); f > 0 and c.glow(p[0], p[1], 34, L.ACC, 150*f); c.circle(p[0], p[1], 19, L.mix(L.PANEL, L.ACC, max(0, f)), edge=L.INK, w=3)
    c.text(xs[0], 730, d.get('left', 'measurements'), 30, L.INK); c.text(xs[-1], 730, d.get('right', 'answer'), 30, L.INK); _a_plot(L, c, 1290, 150, 1790, 620, 'practice', 'error'); s = np.linspace(0, max(u, .01), 200); e = .08 + .85*np.exp(-s*6) + .035*np.sin(s*90)*np.exp(-s*4); c.line(list(zip(1290 + 500*s, 610 - 440*e)), L.COL[2], 5)

def _a_plot(L, c, x0, y0, x1, y1, xl='', yl=''):
    c.rect(x0, y0, x1, y1, L.PANEL, edge=(109, 132, 181), w=2)
    if xl: c.text((x0 + x1)/2, y1 + 26, xl, 26, L.DIM)
    if yl: c.vtext(x0 - 26, (y0 + y1)/2, yl, 26)

# Film pack of CycleLab: the words, pictures and measurements of its films. Copyright (C) 2026 Andrew Thornett,
# Lichfield Radio Observatory (astronomy.me.uk). MIT licence, like the program.
import math, sys
import numpy as np

_KEEP = {}
def _mod(win): return sys.modules[type(win).__module__]             # the program's window module; it holds spectral, sedrate, filters, fringes, ml, preprocess
_WORD = {'m': ('metre', 'metres'), 'cm': ('centimetre', 'centimetres'), 'mm': ('millimetre', 'millimetres'), 'km': ('kilometre', 'kilometres'), 'px': ('pixel', 'pixels'), 'kyr': ('thousand years',)*2, 'ka': ('thousand years',)*2, 'myr': ('million years',)*2, 'yr': ('year', 'years'), 'year': ('year', 'years'), 'years': ('year', 'years'),
         's': ('second', 'seconds'), 'sec': ('second', 'seconds'), 'ms': ('millisecond', 'milliseconds'), 'min': ('minute', 'minutes'), 'h': ('hour', 'hours'), 'hr': ('hour', 'hours'), 'hour': ('hour', 'hours'), 'hours': ('hour', 'hours'), 'd': ('day', 'days'), 'day': ('day', 'days'), 'days': ('day', 'days'), 'unit': ('unit', 'units')}
_HOURS = {'ms': 1/3.6e6, 's': 1/3600., 'sec': 1/3600., 'min': 1/60., 'h': 1., 'hr': 1., 'hour': 1., 'hours': 1., 'd': 24., 'day': 24., 'days': 24., 'yr': 8766., 'year': 8766., 'years': 8766.}
def _many(u): return _WORD.get(u.lower() if u != 'M' else u, (u, u))[1]
_STEPS = ((('ms', 1/3.6e6), ('s', 1/3600.), ('min', 1/60.), ('h', 1.), ('d', 24.)), (('mm', .001), ('cm', .01), ('m', 1.), ('km', 1000.)), (('yr', .001), ('kyr', 1.), ('myr', 1000.)))
def _better(v, u):
    """0.0834 days are better told as 2 hours, and 2,000 thousand years as 2 million years -> the number and its unit"""
    k = {'sec': 's', 'hr': 'h', 'hour': 'h', 'hours': 'h', 'day': 'd', 'days': 'd', 'ka': 'kyr'}.get(u.lower(), u.lower()); a = abs(v)
    for T in _STEPS:
        i = [q for q, _ in T].index(k) if k in [q for q, _ in T] else -1
        if i >= 0 and a and u != 'M':
            time = T is not _STEPS[1]
            if a < (.9995 if time and k not in ('s', 'min') else .0995):
                while i > 0 and a < .9995: a *= T[i][1]/T[i - 1][1]; i -= 1
            elif a >= (1999.5 if k == 'd' or T is _STEPS[2] else 9999.5):
                while i < len(T) - 1 and a*T[i][1]/T[i + 1][1] >= .9995: a *= T[i][1]/T[i + 1][1]; i += 1
            if T[i][0] != k: return math.copysign(a, v), T[i][0]
    return v, u
def _q(L, v, u, sig=3):
    v, u = _better(v, u); a, b = _WORD.get(u.lower(), (u, u))
    if u.lower() not in _WORD and 0 < abs(v) < 1e-3: k, w = (1e6, 'millionth') if abs(v) >= 1e-6 else (1e9, 'billionth'); a, b, v = '%s of a %s' % (w, u), '%ss of a %s' % (w, u), v*k
    t = L.num(v, sig); return '%s %s' % (t, a if t == '1' else b)
def _short(L, v, u, sig=3): v, u = _better(v, u); return '%s %s' % (L.num(v, sig), u if u != 'myr' else 'Myr')
def _is_time(u): return u.lower() in _HOURS or u.lower() in ('kyr', 'ka', 'myr')

# ------------------------------------------------------------------------------------------------ what the tour shows: all of it calculated here
PLANTED = (405, 125, 95, 41, 23, 19)                                # thousand years: the cycles in the demonstration of the program, at 2 cm per thousand years
def _hidden(win):
    """a second window of the program, never on the screen: it shows the demonstration, and yours is left alone"""
    if 'win' not in _KEEP:
        C = sys.modules['PySide6.QtCore']; w = type(win)(); w.setAttribute(C.Qt.WA_DontShowOnScreen, True); w.setAttribute(C.Qt.WA_QuitOnClose, False); w.run_task = lambda fn, done, label: done(fn(lambda p: None)); w.demo_milankovitch(); w.resize(1400, 860); w.show(); _KEEP['win'] = w
    return _KEEP['win']
def _shown(L, tab, do, cap, panel=None, focus=None):
    """the hidden window with one tab open, or only the picture in it"""
    def get(win):
        w = _hidden(win); w.tabs.setCurrentIndex(tab); do(w); return getattr(w, panel).canvas if panel else w
    return L.Live(widget=get, caption=cap, focus=focus)
def _near(found, true, tol=.05):
    """how many of the true periods are in the list of found ones"""
    return sum(any(abs(math.log(f/p)) < tol for f in found) for p in true)
def _red(G, sp, dx):
    """the program's robust red-noise fit (spectral.red_noise) with a quicker running median: the same numbers, twenty times faster (checked in tests/test_film_statistics.py)"""
    import pandas as pd
    f, p = sp.freq, sp.power; w = max(3, int(.2*len(p)) | 1); h = w//2; m = np.log(np.maximum(pd.Series(np.concatenate([np.full(h, p[0]), p, np.full(h, p[-1])])).rolling(w, center=True).median().to_numpy()[h:-h], 1e-300)); R = np.linspace(0., .98, 99); e = m - np.log(1 - R[:, None]**2) + np.log(1 - 2*R[:, None]*np.cos(2*np.pi*f*dx) + R[:, None]**2); a = e.mean(1); i = int(np.argmin(((e - a[:, None])**2).sum(1))); best = 0, R[i], math.exp(a[i])
    d = np.broadcast_to(np.asarray(sp.dof, float), f.shape); k = float(np.median(d)); chi = G.spectral.stats.chi2; sp.rho = float(best[1]); sp.background = G.spectral.ar1_theoretical(f, dx, best[1], best[2]*k/chi.ppf(.5, k)); sp.conf = {.99: sp.background*chi.ppf(.99, d)/d}; return sp
def _listed(G, sp, y, dx, sep):
    """the peaks that the program lists above its 99 per cent line"""
    _red(G, sp, dx); return [p for p in G.spectral.find_peaks_above(sp, .99, min_sep=sep)]
def _demo(win):
    if 'demo' not in _KEEP:
        G = _mod(win); d, v = G.preprocess.synthetic_milankovitch(); y, tr = G.preprocess.detrend(d, v, 'linear'); dx, n = .02, len(y); P = [p*.02 for p in PLANTED]; m = G.spectral.mtm(y, dx, nw=2, pad=4); a = [p['period'] for p in _listed(G, m, y, dx, 4/(n*dx))]; h = G.spectral.periodogram(y, dx, pad=4); b = [p['period'] for p in _listed(G, h, y, dx, 1/(n*dx))]
        f = G.filters.gaussian_bandpass(y, dx, 1/1., 1/.7); env, ph, fi = G.filters.demodulate(f, dx); k = slice(n//20, -n//20); r = G.sedrate.sedrate_scan(y, dx, n_sim=0); i = int(np.nanargmax(r['corr'])); _KEEP['demo'] = dict(d=d, v=v, tr=tr, y=y, low=np.interp(d, d[::6], G.preprocess.lowess(d[::6], v[::6], .3)), m=m, h=h, P=P, a=_near(a, P), b=_near(b, P), f=f, env=env, per=float(np.median(1/fi[k])), rate=float(r['rates'][i]), rates=r['rates'], corr=r['corr'])
    return _KEEP['demo']
def _ar(rng, n, rho):
    e = rng.normal(size=n); q = np.empty(n); q[0] = e[0]/math.sqrt(max(1 - rho*rho, 1e-3))
    for i in range(1, n): q[i] = rho*q[i - 1] + e[i]
    return q
def _noise(win):
    """pure noise, put through the program: its spectra, and how many cycles the table lists"""
    if 'noise' not in _KEEP:
        G = _mod(win); r = np.random.default_rng(3); Z, c = [], []
        for _ in range(24): y = _ar(r, 512, .7); sp = G.spectral.mtm(y, 1., nw=2, pad=4); c.append(len(_listed(G, sp, y, 1., 4/512.))); Z.append(sp.power/sp.conf[.99])
        _KEEP['noise'] = np.array(Z), float(np.mean(c)), int(sum(q == 0 for q in c)), sp.freq
    return _KEEP['noise']
def _leak(win):
    if 'leak' not in _KEEP:
        G = _mod(win); t = np.arange(1000.); y = np.sin(2*np.pi*t/50.3) + 10**-1.5*np.sin(2*np.pi*t/14.1) + .004*np.random.default_rng(2).normal(size=1000); a = G.spectral.periodogram(y, 1., pad=4, window='none'); b = G.spectral.mtm(y, 1., nw=3, pad=4); _KEEP['leak'] = a.freq, a.power/a.power.max(), b.power/b.power.max()
    return _KEEP['leak']
def _faster(win):
    """a section in which the mud settled faster and faster (2, rising to 4 cm in a thousand years): its wavelet, and the program's search for the rate"""
    if 'fast' not in _KEEP:
        G = _mod(win); d = np.arange(1500)*.02; rate = 2 + 2*d/d[-1]; t = np.concatenate([[0], np.cumsum(2./(.5*(rate[1:] + rate[:-1])))]); r = np.random.default_rng(8)            # each step is 2 cm: 2/rate thousand years
        y = sum(a*np.sin(2*np.pi*t/p + r.uniform(0, 6.28)) for p, a in zip(PLANTED, (1, .7, .6, .8, .6, .45))); q = _ar(r, 1500, .6); y = y + .25*q/q.std()*y.std(); y, _ = G.preprocess.detrend(d, y, 'linear'); per, pw, coi = G.spectral.morlet_cwt(y, .02); f = np.linspace(.12, 1.9, 90); Z = np.array([np.interp(f, (1/per)[::-1], (pw/per[:, None])[::-1, i]) for i in range(0, 1500, 12)]).T
        c, rr, C = G.sedrate.evolutive_sedrate(d, y, .02, 10., 1.5, *zip(*G.sedrate.DEFAULT_TARGET), .7, 9, 60, 2); C = np.nan_to_num(C, nan=0.); best = rr[C.argmax(0)]; true = np.interp(c, d, rate); _KEEP['fast'] = dict(d=d, f=f, Z=np.sqrt(Z), c=c, rates=rr, C=C, best=best, true=true, right=float(np.mean(np.abs(np.log(best/true)) < .15)))
    return _KEEP['fast']
def _mirror(win):
    """a made-up interferogram of a mirror with a bump, and the program's reading of it"""
    if 'mir' not in _KEEP:
        G = _mod(win); img, phi = G.fringes.synthetic_fringes(bump=1.5, noise=.05); r = G.fringes.takeda_2d(img, bw_frac=.8); a = lambda p: G.fringes.phase_to_opd(p, 632.8, True); yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]; A = np.c_[np.ones(phi.size), xx.ravel(), yy.ravel()]; c = np.linalg.lstsq(A, phi.ravel(), rcond=None)[0]
        h, true = a(r['phase']), a(phi - (A @ c).reshape(phi.shape)); k = (slice(20, -20),)*2; e = (h - true)[k]; _KEEP['mir'] = img, h, float((e - np.median(e)).std()), float(np.ptp(true[k]))
    return _KEEP['mir']
def _net(win):
    """the network of the program on its demonstration, and on 24 new made-up signals, beside the 99 per cent line"""
    if 'net' not in _KEEP:
        G = _mod(win); D = getattr(win, 'detector', None); o = None
        if D is not None and D.trained:
            q = _demo(win); per, prob, det = D.predict(q['y'], .02, .5); r = np.random.default_rng(777); T = {'net': [0, 0, 0], 'line': [0, 0, 0]}
            for _ in range(24):
                y, dx, true = G.ml.synthetic_example(r)
                while len(y) > 512: y, dx, true = G.ml.synthetic_example(r)      # short ones only: it would take too long
                lists = dict(net=[a['period'] for a in D.predict(y, dx)[2]], line=[a['period'] for a in _listed(G, G.spectral.mtm(y, dx, pad=4), y, dx, 2/len(y))])
                for k, found in lists.items(): good = _near(found, true, .06); T[k][0] += good; T[k][1] += len(found); T[k][2] += len(true)
            o = dict(per=per, prob=prob, det=[a['period'] for a in det], hit=_near([a['period'] for a in det], q['P'], .06), T=T)
        _KEEP['net'] = o
    return _KEEP['net']

# ------------------------------------------------------------------------------------------------ the tour
def _tour(L, win):
    n = L.num; q = _demo(win); Z, c99, none, nf = _noise(win); F = _faster(win); lf, l0, l3 = _leak(win); img, hgt, err, bump = _mirror(win); N = _net(win); sim = ('SIM', 'a made-up section of rock with planted cycles'); per = q['m'].period[::-1]; k = (per < 30) & (per > .1); hp = q['h'].period[::-1]; hk = (hp < 30) & (hp > .1); six = {6: 'all six', 5: 'five of the six', 4: 'four of the six', 3: 'three of the six', 2: 'two of the six', 1: 'only one of the six', 0: 'none of the six'}
    marks = [(p, float(np.interp(p, per, q['m'].power[::-1])), t) for p, t in ((8.1, '8.1 m'), (.82, '0.82 m'))]; hm = [(p, float(np.max(q['h'].power[::-1][np.abs(np.log(hp/p)) < .05])), '%g m' % p) for p in (8.1, 2.5, 1.9, .82)]; ez = lambda w: None
    S = [
     L.scene('Climate clocks in the rock', ('ILL', 'not to scale'), L.Art('climate_cycles', 'The Earth nods and sways, and the mud keeps the record'), [
        (1, 'The Earth\'s orbit and the tilt of its axis change slowly. Climate follows, and leaves its mark in mud, layer upon layer.'),
        (2, '+The slowest of these cycles takes four hundred thousand years, the fastest nineteen thousand. So a core of rock is a recording. But nobody tells us how fast the tape was running, and it is full of noise. That is the puzzle this program was built for.'),
        (3, '+The same mathematics works for tides, for radio signals, and for anything else that might repeat.')]),
     L.scene('One window, seven steps', ('SIM', 'the program with its own demonstration'), _shown(L, 0, ez, 'The first step: prepare the data'), [
        (2, 'This is the program. The steps run from left to right, from loading the data to a neural network.'),
        (2, 'Its demonstration is a made-up section of rock, thirty metres long, with six cycles planted in it. So we know the answer, and we can test the tools.')]),
     L.scene('First, take out the drift', sim, L.Line(q['d'], [(q['v'], 'the section'), (q['tr'], 'straight line'), (q['low'], 'flexible curve')], 'Depth (m)', 'Colour of the rock', 'What is drift, and what is a cycle?'), [
        (2, 'First it puts the samples on an even grid, and removes the slow drift, because drift looks like one enormous cycle.'),
        (3, '+A straight line is the safest. A flexible curve follows more, but it can swallow a real long cycle. If your result depends on that choice, be suspicious.')], 2),
     L.scene('The spectrum', sim, L.Line(per[k], [(q['m'].power[::-1][k], 'multitaper'), (q['m'].conf[.99][::-1][k], '99 % line')], 'Period (m)', 'Power', 'How strong is each rhythm?', marks=marks, logx=True, logy=True), [
        (1, 'A spectrum shows how strong each rhythm is. This is a made-up section of rock, with six cycles planted in it. In the list of the program, %s planted cycles stand above the noise.' % six[q['a']]),
        (2, '+The method is called multitaper: it looks at the same data through several windows, and averages. That is steady, but the peaks are broad, and long cycles can melt into one. The Hann periodogram has sharper peaks and more scatter. Its list holds %s.' % six[q['b']], L.Line(hp[hk], [(q['h'].power[::-1][hk], 'Hann periodogram'), (q['h'].conf[.99][::-1][hk], '99 % line')], 'Period (m)', 'Power', 'Sharper peaks, more scatter', marks=hm, logx=True, logy=True)),
        (3, '+The third method, Lomb Scargle, works straight from uneven samples. Choose it when there are gaps.')]),
     L.scene('A whisper beside a shout', ('SIM', 'two known cycles, one a thousand times weaker'), L.Line(lf, [(l0, 'plain spectrum'), (l3, 'multitaper')], 'Cycles per sample', 'Power', 'One strong cycle, and one a thousand times weaker', logy=True, yrange=(1e-9, 4), marks=[(1/14.1, 1e-3, 'the weak one')]), [
        (2, 'Here is one strong cycle, and beside it one a thousand times weaker in power. In a plain spectrum the strong one spills over everything.'),
        (3, '+The multitaper keeps it in its place, and the weak one appears. That is why it is the first choice of this program.')], 3),
     L.scene('Noise makes cycles too', ('SIM', '24 series of pure noise, made for this film'), L.Surface(Z, (float(nf[0]), float(nf[-1])), (1, 24), 'Cycles per sample', 'Series', 'Power', caption='Pure noise: the peaks above 1 pass the 99 % line', how='max', spin=(-68, -36), lim=(0, 1.4)), [
        (1, 'Now the warning. This is pure noise: twenty-four series, with nothing in them at all. Yet the program lists about %s cycles in each, above its ninety-nine per cent line.' % n(c99, 2)),
        (1, '+Nothing is broken. That line is meant for one frequency, and you are looking at hundreds. So one peak above the line proves nothing.'),
        (3, 'Natural noise is red: each value resembles the last, so slow wiggles are stronger than fast ones. The program fits that background first, and draws its lines above it.')]),
     L.scene('When does it happen?', ('SIM', 'the mud settled faster and faster'), L.Surface(F['Z'], (0, 30), (float(F['f'][0]), float(F['f'][-1])), 'Depth (m)', 'Cycles per metre', 'Strength', caption='The wavelet: every rhythm, all along the core', spin=(-66, -34)), [
        (1, 'One spectrum assumes that nothing changes. The wavelet shows each rhythm all along the core. Here the mud settled faster and faster, and every ridge bends.'),
        (2, '+The same thousand years fill more and more rock. The wavelet uses a short window for fast cycles, and a long one for slow cycles. At both ends of a core it runs out of data. Do not trust what you see there.')]),
     L.scene('Pull out one cycle', sim, L.Line(q['d'], [(q['y'], 'the section'), (q['f'], 'the band from 0.7 to 1 m'), (q['env'], 'its strength')], 'Depth (m)', 'Value', 'One band, and nothing else'), [
        (2, 'A filter keeps one band and throws the rest away. The envelope shows how the cycle swells and fades. The filter finds a period of %s metres. We planted 0.82.' % n(q['per'], 2)),
        (3, '+But a filter turns any noise into a smooth wave. So prove the cycle first, and filter afterwards.')], 2),
     L.scene('How fast did the mud settle?', sim, L.Line(q['rates'], q['corr'], 'Centimetres in a thousand years', 'Match with the orbit', 'Many trial rates, one best match', logx=True, fill=True, marks=[(q['rate'], float(np.nanmax(q['corr'])), '%s cm' % n(q['rate'], 2))]), [
        (1, 'Now the clever part. Each settling rate turns metres into years in a different way. The program tries many, and asks which one lines the peaks up with the known cycles of the orbit. The best match here is %s centimetres in a thousand years. We planted two.' % n(q['rate'], 2)),
        (2, '+It also asks how often noise would match as well at that rate. But you pick the best of many rates, so ask for much more than one chance in twenty, or for an independent date.', _shown(L, 4, lambda w: (w.sed_sim.setValue(40), w.run_sedrate()), 'The search in the program: match, chance, and number of cycles that fit', 'plot_sed'))]),
     L.scene('When the rate changes', ('SIM', 'rate planted: 2, rising to 4 cm in a thousand years'), L.Surface(np.array([np.interp(np.linspace(.8, 8, 80), F['rates'], F['C'][:, i]) for i in range(F['C'].shape[1])]).T, (float(F['c'][0]), float(F['c'][-1])), (.8, 8), 'Depth (m)', 'cm in 1000 years', 'Match', caption='The match, for every depth and every trial rate', spin=(-68, -36), lim=(0, float(F['C'].max()))), [
        (2, 'Rates change, so there is a sliding search. Several ridges run side by side, because the periods of the orbit are nearly multiples of one another. ' + ('The highest point sits on the true ridge in %s of the windows.' % L.share(round(F['right']*len(F['c'])), len(F['c'])) if F['right'] < .97 else 'Here the highest point follows the true ridge all the way.')),
        (3, '+So use a long window, limit the range with what the geology allows, and look at the whole landscape, not only at its highest point.')], 2),
     L.scene('From depth to time', ('PROG', 'two ways to make a time scale'), L.Cards([('One rate', ['Simple and honest', 'For short, even sections']), ('Tie points', ['Known depths and ages', 'Straight lines between them']), ('Beware', ['Tuning to a cycle', 'creates that cycle', 'Check with another one'])], 'After that, make the spectrum again, in time'), [
        (3, 'Then depth becomes time, with one rate, or through points of known age. Beware of going round in circles. If you stretch a core to fit the forty-one thousand year cycle, you will certainly find one. The test is whether the other cycles become sharper too.')], 3),
     L.scene('Stripes into nanometres', ('SIM', 'a made-up mirror with a bump'), L.Heat(img, (0, img.shape[1]), (0, img.shape[0]), 'Pixels', 'Pixels', 'Brightness', 'Stripes of laser light on a mirror', cmap='grey'), [
        (1, 'The same mathematics reads stripes of light. Where a mirror is raised, the stripes shift sideways.'),
        (1, '+The program follows that shift, and turns it into height. This bump is %s nanometres high, less than one wave of red light. The error of the map is about %s nanometres.' % (n(bump, 2), n(err, 2)), L.Surface(hgt[16:-16, 16:-16], (16, img.shape[1] - 16), (16, img.shape[0] - 16), 'Pixels', 'Pixels', 'Height (nm)', caption='The height of the mirror, from the stripes', spin=(-68, -36), lim=(float(np.percentile(hgt, 1)), float(np.percentile(hgt, 99.8))))),
        (3, '+Tick double pass when the light travels there and back, as it does off a mirror. And a step of more than half a stripe from one pixel to the next cannot be followed by any method of this kind.')])]
    if N:
        a, b = N['T']['net'], N['T']['line']; prec = lambda t: 100.*t[0]/max(t[1], 1); rec = lambda t: 100.*t[0]/max(t[2], 1); d = len(N['det']); hit = min(N['hit'], d)
        S.append(L.scene('The neural network', ('ILL', 'a simplified drawing'), L.Art('network', 'It has practised on made-up signals', left='the spectrum', right='a cycle, or not?'), [
            (1, 'And there is a neural network. It has practised on thousands of made-up signals, and learned what real cycles look like above the noise.'),
            (3, '+You can teach it with your own series, if you truly know their cycles. But a taught network keeps copies of your data in its file, so think before you give that file away.')], 2))
        S.append(L.scene('The network at work', ('SIM', 'the made-up section, and 24 new made-up signals'), L.Line(N['per'][::-1], N['prob'][::-1], 'Period (m)', 'Probability of a cycle', 'What the network says about the section', logx=True, fill=True, yrange=(0, 1.12), vlines=[(p, '') for p in q['P']]), [
            (2, 'In the made-up section of rock it names %s. %s' % (L.count(d, 'cycle'), 'It found nothing there, although six were planted.' if not d else 'We planted every one of them.' if hit == d and d > 1 else 'We planted it.' if hit == d else 'We planted %s of them. The rest are false.' % (L.num(hit) if hit else 'none') if hit else 'We planted none of them.')),
            (2, '+We gave it twenty-four new signals as well. Of the cycles it named, %s per cent were real. In the list above the ninety-nine per cent line, it was %s.%s' % (n(prec(a), 2), n(prec(b), 2), ' The price: it found %s per cent of the cycles, and the line %s.' % (n(rec(a), 2), n(rec(b), 2)) if rec(a) < rec(b) else ''), L.Bars(['named cycles that were real', 'real cycles that were found'], [[prec(a), rec(a)], [prec(b), rec(b)]], ylabel='Per cent', caption='24 new signals', series=['network', '99 % line']))], 2))
    S.append(L.scene('When may you believe a cycle?', ('PROG', 'the questions to ask'), L.Cards([('Ask', ['Did you expect it?', 'Is it in both halves?', 'Do two methods agree?']), ('Be careful with', ['The 95 and 99 % lines', 'Settling rates', 'Gaps, ends and trends']), ('And always', ['Look for a cause'])]), [
        (1, 'So when may you believe a cycle? If you expected it before you looked. If it appears in both halves of the data. If two methods agree. And if there is a cause.'),
        (2, '+The program gives you the tools for all of that. It cannot do the doubting for you.')]))
    return S

# ------------------------------------------------------------------------------------------------ the results: the measurements
def _made(win):
    """are these the made-up demonstrations of the program?"""
    G = _mod(win); o = set()
    try:
        y = np.asarray(win.df[win.ycol.currentText()], float); a = G.preprocess.synthetic_milankovitch()[1]
        if len(y) == len(a) and np.allclose(y, a): o.add('series')
        if len(y) == 2000:
            x = np.arange(2000.); ph = 2*np.pi*np.cumsum(1/(15*(1 + .25*x/2000))); b = .5 + .4*(1 - .3*x/2000)*np.cos(ph) + .08*np.random.default_rng(2).normal(size=2000)
            if np.allclose(y, b): o.add('series')
    except Exception: pass
    try:
        if win.img is not None and win.img.shape == (256, 320) and np.allclose(win.img, G.fringes.synthetic_fringes(bump=1.5, noise=.05)[0]): o.add('image')
    except Exception: pass
    return o
ODDS = .01                                                          # a peak counts when pure noise would give one as high anywhere in the spectrum once in a hundred times
def _ground(f, p, T):
    """the level of the noise at every frequency, judged from its neighbourhood: medians of narrow bands, and through each nine neighbouring bands a robust straight line (log-log).
    The red-noise curve of the program has one shape only: ordinary noise of another shape (a random walk with white noise on it, say) crosses its lines at once"""
    E = [1./T]
    while E[-1] < f[-1]: E.append(E[-1] + max(3./T, .12*E[-1]))
    E = np.array(E[:-1] + [f[-1]*1.0001] if len(E) > 2 and E[-1] - f[-1] > .5*(E[-1] - E[-2]) else E); i = np.searchsorted(f, E); X, Y = [], []
    for a, b in zip(i, i[1:]):
        if b > a: X.append(float(np.log(f[a:b]).mean())); Y.append(float(np.median(np.log(np.maximum(p[a:b], 1e-300)))) - math.log(math.log(2)))
    X, Y = np.array(X), np.array(Y); m = len(X); w = min(9, m); Z = np.empty(m); u, v = np.triu_indices(w, 1)
    for j in range(m): a = min(max(0, j - w//2), m - w); x, y = X[a:a + w], Y[a:a + w]; s = float(np.median((y[v] - y[u])/(x[v] - x[u]))) if w > 2 else 0.; Z[j] = s*X[j] + np.median(y - s*x)
    lf = np.log(f); g = np.interp(lf, X, Z)
    if m > 1: g = np.where(lf < X[0], Z[0] + (lf - X[0])*(Z[1] - Z[0])/(X[1] - X[0]), g)
    return np.exp(np.maximum(g, math.log(max(p.max(), 1e-300)) - 60))
def _need(n): return math.log(4*n/ODDS) + 30/math.sqrt(n)          # how far above the noise a peak must be; calibrated with pure noise of eight kinds (tests/test_film_statistics.py of CycleLab V0.2)
def _look(G, y, dx):
    """the peaks of a series that stand clear of chance, although hundreds of frequencies were searched"""
    n = len(y); T = n*dx; sp = G.spectral.periodogram(y, dx, pad=4); f, p = sp.freq, sp.power; bg = sp.background = _ground(f, p, T); need = _need(n); r = p/bg; k = (f > 3.9/T) & (f < .98*.5/dx) & (p > 1e-5*p.max()); up = np.flatnonzero(k & (r > need)); pk = [i for i in up if 0 < i < len(p) - 1 and p[i] >= p[i - 1] and p[i] > p[i + 1]]; keep = []
    for i in sorted(pk, key=lambda i: -p[i]):                       # the feet of a strong peak are not peaks of their own
        s = [abs(f[i] - f[j])*T for j in keep]
        if all(q < 1.8 or p[i] > 5*p[j]/(math.pi*q*(q*q - 1))**2 for q, j in zip(s, keep)): keep.append(i)
    keep.sort(); runs = []
    for i in keep:                                                  # neighbours that never sink back to the noise between them belong together: a rhythm that drifts
        if runs and ((f[i] - f[runs[-1][-1]])*T < 1.6 or r[runs[-1][-1]:i].min() > need): runs[-1].append(i)
        else: runs.append([i])
    out = []; tot = p[f > 1./T].sum()
    for q in runs:
        a, b = q[0], q[-1]; i = max(q, key=lambda i: p[i]); w = int(math.ceil(1.6/(T*(f[1] - f[0])))); lo, hi = max(0, a - w), min(len(p), b + w + 1); l, c, h = np.log(np.maximum(p[i - 1:i + 2], 1e-300)); d = l - 2*c + h; fr = f[i] + (.5*(l - h)/d if d else 0)*(f[1] - f[0]); out.append(dict(f=float(fr), P=float(1/fr), top=float(r[i]), share=float(p[lo:hi].sum()/tot), f0=float(f[a]), f1=float(f[b]), wide=(f[b] - f[a])*T > 5, h=i))
    return sp, need, sorted(out, key=lambda q: -q['share'])
HALF = 5.                                                           # in each half, at the place where the whole record has its peak
def _halves(G, y, dx, f):
    """is the rhythm in the first half and in the second?"""
    o = []
    for h in (y[:len(y)//2], y[len(y)//2:]):
        t = np.arange(len(h)); h = h - np.polyval(np.polyfit(t, h, 1), t); sp = G.spectral.periodogram(h, dx, pad=4); g = _ground(sp.freq, sp.power, len(h)*dx); k = np.abs(sp.freq - f) < 1.6/(len(h)*dx); o.append(float((sp.power[k]/g[k]).max()) if k.any() else 0.)
    return o
def _band(G, y, dx, c):
    """the rhythm by itself: filtered, its strength and its period along the record (without the ends)"""
    n = len(y); T = n*dx; lo, hi = c['f0'] - max(2/T, .1*c['f0']), c['f1'] + max(2/T, .1*c['f1']); lo = max(lo, .5*c['f0']); v = G.filters.flattop_bandpass(y, dx, lo, min(hi, .49/dx)); env, ph, fi = G.filters.demodulate(v, dx); e = max(int(.06*n), min(int(1/(c['f']*dx)), n//5)); return v, env, fi, e
def _measure(win):
    G = _mod(win); y = np.asarray(win.y, float); x = np.asarray(win.x, float); key = (id(win.y), len(y), float(y[0]), float(y[-1]), win.units(), id(win.detector), float(win.nn_thr.value()), win.sed_target.text(), win.sed_min.value(), win.sed_max.value())
    if _KEEP.get('k') == key: return _KEEP['m']
    u = win.units(); o = dict(u=u, n=len(win.xc), N=len(y), dx=float(win.dx), T=len(y)*float(win.dx), raw=np.asarray(win.yi, float), trend=np.asarray(win.trend, float), x=x, each=1); s = np.diff(win.xc); med = float(np.median(s)); o['uneven'] = bool(s.std() > 1e-3*s.mean()); o['gap'] = float(s.max()); o['lost'] = float((s[s > 3.5*med] - med).sum()/max(s.sum(), 1e-300)); o['gaps'] = int((s > 3.5*med).sum()); o['med'] = med; o['line'] = win.detrend_combo.currentText()
    big = max(float(np.abs(o['raw']).max()), 1e-300); o['flat'] = float(y.std()) < 1e-9*big; o['few'] = len(y) < 64
    if len(y) > 8192: k = int(math.ceil(len(y)/8192.)); m = len(y)//k; y = y[:m*k].reshape(m, k).mean(1); x = x[:m*k].reshape(m, k).mean(1); o['each'] = k
    dx = o['dx']*o['each']; o['y'], o['xx'], o['d'] = y, x, dx
    if o['flat'] or o['few']: _KEEP['k'], _KEEP['m'] = key, o; return o
    sp, need, C = _look(G, y, dx); o['sp'], o['need'], o['C'] = sp, need, C; T = len(y)*dx
    for c in C: c['two'] = _halves(G, y, dx, c['f']); c['both'] = min(c['two']) > HALF
    if C:                                                           # overtones of the strongest rhythm, and the strongest rhythm along the record
        m = C[0]
        for c in C[1:]: k = c['f']/m['f']; c['tone'] = int(round(k)) if round(k) >= 2 and round(k) <= 20 and abs(k - round(k))*m['f']*T < .7 and not m['wide'] else 0
        a = sum(c.get('tone', 0) > 0 for c in C); b = min(1., 1.4/(m['f']*T)); o['sure'] = a > 0 and sum(math.comb(len(C) - 1, i)*b**i*(1 - b)**(len(C) - 1 - i) for i in range(a, len(C))) < .03       # that so many agree by chance
        m = o['main'] = ([c for c in C if c['both']] or C)[0]
        v, env, fi, e = _band(G, y, dx, m); o['v'], o['env'], o['e'] = v, env, e; q = (len(y) - 2*e)//5; a, b = np.median(fi[e:e + q]), np.median(fi[-e - q:-e]); o['ends'] = (float(1/a), float(1/b)) if a > 0 and b > 0 else (m['P'],)*2; E = env[e:-e]; o['drift'] = m['wide'] and m['both'] and min(env[e:e + q].mean(), env[-e - q:-e].mean()) > .3*E.max() and abs(math.log(o['ends'][0]/o['ends'][1])) > .06; o['weak'] = float(E.min()/E.max()); o['most'] = float(x[e + int(E.argmax())]); o['least'] = float(x[e + int(E.argmin())])
        ph = (x - x[0])/m['P']; B = 24; j = np.minimum((ph % 1*B).astype(int), B - 1); N = np.bincount(j, minlength=B); o['fold'] = np.where(N > 0, np.bincount(j, y, B)/np.maximum(N, 1), np.nan); o['err'] = np.array([y[j == a].std()/math.sqrt(max(N[a], 1)) if N[a] > 1 else 0 for a in range(B)]); o['turns'] = float(ph[-1])
    sm = G.spectral.mtm(y, dx, nw=2, pad=4); L99 = [p for p in _listed(G, sm, y, dx, 4/T) if p['period'] < T]; o['listed'] = len(L99); r = np.random.default_rng(4); k = min(len(y), 1024); w = []
    for _ in range(10): z = _ar(r, k, min(sm.rho or 0, .97)); w.append(sum(p['period'] < k*dx for p in _listed(G, G.spectral.mtm(z, dx, nw=2, pad=4), z, dx, 4/(k*dx))))
    o['chance'] = float(np.mean(w))*len(y)/k; per, pw, coi = G.spectral.morlet_cwt(y, dx); o['wave'] = per, pw
    D = getattr(win, 'detector', None)
    if D is not None and D.trained:
        try: o['net'] = D.predict(y, dx, float(win.nn_thr.value()))
        except Exception: pass
    if u == 'm' and len(y) >= 200:
        try: o['rate'] = _rate(G, win, y, dx)
        except Exception: pass
    _KEEP['k'], _KEEP['m'] = key, o; return o
def _comb(G, freq, R, per, wt, width, fn, fr):
    """sedrate._corr_for_rates for many series on the same grid: the comb of the orbit is worked out once per rate (the same numbers; checked in tests/test_film_statistics.py)"""
    K, nf = [], np.zeros(len(R), int); per, wt = np.asarray(per, float), np.asarray(wt, float)
    for i, sr in enumerate(R):
        ft = 1/(per*sr/100); k = (ft < .9*fn) & (ft > 2*fr); nf[i] = k.sum(); m = np.flatnonzero((freq >= ft[k].min()*.7) & (freq <= ft[k].max()*1.3)) if nf[i] > 1 else []
        if len(m) < 5: K.append(None); continue
        b = G.sedrate._target_curve(freq[m], ft[k], wt[k], width); b = b - b.mean(); q = math.sqrt((b*b).sum()); K.append((m[0], m[-1] + 1, b/q) if q > 0 else None)
    def fit(power):
        lp = np.log(power + 1e-300); out = np.full(len(R), np.nan)
        for i, q in enumerate(K):
            if q: a = lp[q[0]:q[1]]; a = a - a.mean(); d = math.sqrt((a*a).sum()); out[i] = (a*q[2]).sum()/d if d > 0 else np.nan
        return out
    return fit, nf
def _rate(G, win, y, dx, sims=40):
    """the settling rate that fits best, and how many of 40 noise series of the same colour fit as well at ANY rate (the program asks this for one rate only)"""
    per, wt = win._target(); R = np.geomspace(win.sed_min.value(), win.sed_max.value(), 120); fn, fr = .5/dx, 1/(len(y)*dx); f0 = G.spectral.mtm(y, dx, nw=2., pad=4); comb, nf = _comb(G, f0.freq, R, per, wt, 2*fr, fn, fr); fit = lambda z: comb(G.spectral.mtm(z, dx, nw=2., pad=4).power); C = comb(f0.power); ok = (nf >= min(4, len(per))) & np.isfinite(C)
    if ok.sum() < 8: return None
    i = int(np.argmax(np.where(ok, C, -9))); r = np.random.default_rng(6); rho = G.spectral.lag1(y); as_good = sum(np.nanmax(np.where(ok, fit(_ar(r, len(y), rho)), np.nan)) >= C[i] for _ in range(sims)); return dict(R=R, C=np.where(ok, C, np.nan), best=float(R[i]), top=float(C[i]), good=int(as_good), sims=sims, nf=int(nf[i]), n=len(per))
def _apart(marks, lo, hi):
    """labels only where they do not cover one another; the strongest come first"""
    o = []
    for q in marks:
        if all(abs(math.log(q[0]/a[0])) > .1*math.log(hi/lo) for a in o): o.append(q)
    return o
def _known(P, rel, u):
    """a rhythm with a name? P: period, rel: how well the record can tell it"""
    if rel > .06: return ''
    t = u.lower(); tol = max(rel, .01)
    if t in _HOURS: h = P*_HOURS[t]; K = [(24., 'one day. Suspect the Sun first, then the temperature, then people'), (12., 'half a day'), (12.42, 'the tide of the Moon'), (24.84, 'one day of the Moon'), (168., 'one week. Nature has no weeks, so suspect people'), (654.7, 'one turn of the Sun'), (8766., 'one year')]
    elif t in ('kyr', 'ka'): h = P; x = '. But if this time scale was tuned to that beat, it proves nothing'; K = [(405., 'the slowest beat of the Earth\'s orbit' + x), (125., 'a beat of the Earth\'s orbit' + x), (95., 'a beat of the Earth\'s orbit' + x), (41., 'the beat of the tilt of the Earth\'s axis' + x), (23., 'a beat of the slow wobble of the Earth\'s axis' + x), (19., 'a beat of the slow wobble of the Earth\'s axis' + x)]
    else: return ''
    m = [w for k, w in K if abs(h/k - 1) <= tol]; return m[0] if len(m) == 1 else ''
def _smooth(y, w):
    if w < 2: return y
    c = np.concatenate([[0], np.cumsum(y)]); i = np.arange(len(y)) - w//2; j = np.minimum(i + w, len(y)); i = np.maximum(i, 0); return (c[j] - c[i])/(j - i)

# ------------------------------------------------------------------------------------------------ the results: the words
def _series(L, win, made):
    o = _measure(win); n = L.num; u = o['u']; many = _many(u); Q = lambda v, s=3: _q(L, v, u, s); tag = ('SIM', 'a demonstration of the program: made-up data') if made else ('DATA', 'measured in the series that is loaded'); x, S = o['x'], []; tl = 'Time (%s)' % u if _is_time(u) else 'Position (%s)' % u; xr = (float(o['xx'][0]), float(o['xx'][-1])); pic = L.Line(x, [(o['raw'], 'the data')] + ([(o['trend'], 'the trend')] if o['line'] != 'none' else []), tl, 'Value', 'The series')
    say = [(1, ('This series is made up: it is a demonstration of the program. It has %s, over %s.' if made else 'This series has %s, over %s.') % (L.count(o['n'], 'sample'), Q(o['T'])))]
    if o['few']:
        S.append(L.scene('The series', tag, pic, say + [(1, 'That is too short for an honest test. A cycle has to come back several times, and between two crests there must be room for a few samples. With fewer than sixty-four samples, this film makes no claim.')])); return S, dict(head='too short to test', facts=[(L.count(o['n'], 'sample'), 'in the series')])
    if o['flat']:
        S.append(L.scene('The series', tag, pic, say + [(1, 'And when the slow trend is taken out, nothing is left. Every value follows from the one before. There is no rhythm in it, and no noise either.')])); return S, dict(head='nothing but a trend', facts=[(L.count(o['n'], 'sample'), 'in the series'), ('nothing', 'left without the trend')])
    say.append((2, 'With one sample every %s, nothing faster than %s can be seen. And for this film, a cycle has to come back at least four times: so nothing slower than %s counts.' % (Q(o['dx'], 2)[2:] if Q(o['dx'], 2).startswith('1 ') else Q(o['dx'], 2), Q(2*o['dx'], 2), Q(o['T']/3.9, 2))))
    if o['each'] > 1: say.append((2, 'To save time, this film averages every %d samples. So here nothing faster than %s is tested. The program itself uses them all.' % (o['each'], Q(2*o['d'], 2))))
    if o['uneven'] and o['lost'] > .02: say.append((1, 'There %s in it: %s of the whole. The program draws a straight line across each gap, and such a line can look like part of a slow wave. The Lomb Scargle method on the Spectrum tab does without such lines, so compare the two.' % ('is a gap' if o['gaps'] == 1 else 'are %s gaps' % n(o['gaps']), '%s%%' % n(100*o['lost'], 2))))
    elif o['uneven']: say.append((3, 'The samples are not quite evenly spaced. The program puts them on an even grid first. That blurs the fastest changes a little.'))
    S.append(L.scene('The series', tag, pic, say))
    sp, C, T = o['sp'], o['C'], len(o['y'])*o['d']; per = sp.period[::-1]; k = per < T/1.5; m = C[0] if C else None; M = o.get('main'); line = (sp.background*o['need'])[::-1]; pw = np.maximum(sp.power[::-1], sp.power.max()*1e-9)
    firm = [c for c in C if c['both']]; rel = lambda c: .5/(c['f']*T); mk = [(c['P'], float(sp.power[c['h']]), _short(L, c['P'], u)) for c in C[:5]]; mk = _apart(mk, float(per[0]), float(per[k][-1]))
    pic = L.Line(per[k], [(pw[k], 'strength'), (line[k], 'the limit of chance')], 'Period (%s)' % u, 'Power', 'The spectrum: how strong is each rhythm?', marks=mk, logx=True, logy=True)
    if not C:
        say = [(1, 'This is its spectrum: how strong each rhythm is. The upper line is the limit of chance: pure noise would cross it, anywhere, only once or twice in a hundred records like this.'), (1, '+Nothing crosses it. There is no steady rhythm here that this record can prove.')]
        if o['listed']: say.append((2, 'The table of the program may still list %s above its ninety-nine per cent line. That line is meant for one frequency, and here we look at hundreds. In pure noise like this, about %s would be listed.' % (L.count(o['listed'], 'peak'), n(max(o['chance'], .1), 2))))
        say.append((3, '+That does not mean that there is nothing. A rhythm can be too weak to see in this noise, and one that keeps changing its period can hide from this test. Longer records see deeper.'))
    else:
        head = 'One rhythm crosses it' if len(C) == 1 else '%s rhythms cross it' % {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}.get(len(C), n(len(C)))
        what = ('a rhythm that changes its period along the record' if o['drift'] and M is m else 'a broad, unsteady rhythm near %s' % Q(m['P'], 2)) if m['wide'] else 'a cycle of %s' % Q(m['P'], 3 if rel(m) < .01 else 2)
        say = [(1, 'This is its spectrum: how strong each rhythm is. The upper line is the limit of chance: pure noise would cross it, anywhere, only once or twice in a hundred records like this.'), (1, '+%s. %s %s. It carries %s%% of all the ups and downs.' % (head, 'It is' if len(C) == 1 else 'The strongest is', what, n(100*m['share'], 2)))]
        w = _known(m['P'], rel(m), u) if not m['wide'] else ''
        if w: say.append((1, w.replace('one day. Suspect', 'A day, so suspect') + '.' if w.startswith('one day.') else 'The strongest is close to %s.' % w))
        elif not m['wide'] and rel(m) > .02: say.append((3, 'The record holds only about %s turns of it. So the period is uncertain by some %s%%.' % (n(m['f']*T, 2), n(100*rel(m), 1))))
        t = [c for c in C[1:] if c.get('tone')]; rest = [c for c in C[1:] if not c.get('tone')]; sure = o.get('sure')
        if t: say.append((2, ('One of the others, %s, %s an exact fraction of it%s.' % (Q(t[0]['P'], 2), *(('is', ': an overtone') if sure else ('is close to', ''))) if len(t) == 1 else '%s %s exact fractions of it%s.' % ('All the others' if not rest else {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five'}.get(len(t), 'Many') + ' of the others', *(('are', ': overtones') if sure else ('are close to', '')))) + (' They belong to the same rhythm, and only say that it is not a smooth wave.' if sure else ' That can be chance in so short a record. %s part of the same rhythm, or %s own.' % (('It may be', 'a cycle of its') if len(t) == 1 else ('They may be', 'cycles of their')))))
        if rest: say.append((2, 'Then there %s %s.' % ('is one of' if len(rest) == 1 else 'are cycles of', _periods(L, [c['P'] for c in rest[:4]], u, [3 if rel(c) < .01 else 2 for c in rest[:4]]))))
        if o['listed'] > len(C) + 1: say.append((3, 'The table of the program lists %s above its ninety-nine per cent line. That line is meant for one frequency, and here we look at hundreds. In pure noise like this, about %s would be listed.' % (L.count(o['listed'], 'peak'), n(max(o['chance'], .1), 2))))
    S.append(L.scene('The spectrum', tag, pic, say))
    if C:
        q = C[:5]; bars = L.Bars([_short(L, c['P'], u) for c in q], [[c['two'][0] for c in q], [c['two'][1] for c in q]], ylabel='Times stronger than the noise', caption='The first half against the second', series=['first half', 'second half'])
        if len(q) == 1: say = [(1, 'Now cut the record in two, and ask again. %s' % ('It is there in the first half, and in the second. That is how a real rhythm behaves.' if m['both'] else 'It is clear in one half only. Something happened there, once. That is not yet a rhythm.'))]
        elif len([c for c in q if c['both']]) == len(q): say = [(1, 'Now cut the record in two, and ask again. %s of them are there in the first half, and in the second. That is how real rhythms behave.' % ('Both' if len(q) == 2 else 'All'))]
        elif any(c['both'] for c in q): say = [(1, 'Now cut the record in two, and ask again. %s of the %s appear in both halves, and those are the ones to believe.%s' % (*(('', 'One', 'Two', 'Three', 'Four', 'Five')[v] if i == 0 else ('', 'one', 'two', 'three', 'four', 'five')[v] for i, v in enumerate((sum(c['both'] for c in q), len(q)))), '' if m['both'] else ' The strongest one is not among them.') if sum(c['both'] for c in q) > 1 else 'Now cut the record in two, and ask again. Only one of the %s appears in both halves: %s.' % (('', 'one', 'two', 'three', 'four', 'five')[len(q)], Q([c for c in q if c['both']][0]['P'])))]
        else: say = [(1, 'Now cut the record in two, and ask again. None of them is clear in both halves. So something changed in this record, once or twice. That is not yet a rhythm.')]
        if len(q) > 1 and any(c['two'][0] > HALF or c['two'][1] > HALF for c in q if not c['both']) or not m['both'] and len(q) > 1: say.append((3, '+Be fair to the others: half a record is a weaker witness. Faint rhythms sink into the noise there, and close neighbours melt together.'))
        S.append(L.scene('In both halves?', tag, bars, say))
        # the rhythm along the record
        P, W = o['wave']; f = np.linspace(.35*M['f'], min(3.2*M['f'], .98/P[0]), 80); i = np.linspace(0, W.shape[1] - 1, min(400, W.shape[1])).astype(int); Z = np.array([np.interp(f, (1/P)[::-1], (W[:, a]/P)[::-1]) for a in i]).T; cu = 'Cycles per %s' % (_WORD.get(u.lower(), (u, u))[0] if u.lower() not in ('kyr', 'ka', 'myr') else 'thousand years' if u.lower() != 'myr' else 'million years')
        say = [(1, ('Here is the rhythm all along the record. ' if len(C) == 1 else 'Here is the %s, all along the record. ' % ('strongest of these' if M is not m else 'strongest one')) + ('Its period changes, from %s near the start to %s near the end.' % (Q(o['ends'][0], 3), Q(o['ends'][1], 3)) if o['drift'] else 'It keeps nearly the same strength from end to end.' if o['weak'] > .6 else 'It swells and fades. On the scale, it is strongest near %s, and at its weakest it has only %s%% of that.' % (Q(o['most'], 2), n(100*o['weak'], 2)) if o['weak'] > .02 else 'It swells and fades. On the scale, it is strongest near %s, and in some places it almost disappears.' % Q(o['most'], 2))), (3, '+The height is the strength, and the rhythms lie side by side, slow ones in front. At both ends the wavelet runs out of data, so do not read anything there.')]
        S.append(L.scene('Along the record', tag, L.Surface(np.sqrt(Z), xr, (float(f[0]), float(f[-1])), tl, cu, 'Strength', caption='The wavelet of the record', spin=(-68, -36)), say))
        if M['both'] and not M['wide'] and o['turns'] > 4:
            c = _smooth(o['y'], max(1, int(M['P']/o['d']/10))); a = 2*np.pi*(o['xx'] - o['xx'][0])/M['P']; lim = tuple(np.percentile(c, [3, 97])); fold = o['fold']; amp = float(np.nanmax(fold) - np.nanmin(fold)); clean = np.nanmean(o['err']) < .2*amp; one = _q(L, M['P'], u, 3 if rel(M) < .01 else 2)
            S.append(L.scene('Round and round', tag, L.Cloud(np.cos(a), np.sin(a), o['xx'], c, xlabel='', ylabel='', zlabel=tl, clabel='Value', caption='The record on a cylinder: one turn is %s' % one, lim=lim if lim[1] > lim[0] else None, size=6, spin=(-60, 40), el=20), [
                (2, 'Now lay the whole record round a cylinder, one turn for every cycle. The colour is the value. %s' % ('High values gather on one side, low values on the other, turn after turn: the rhythm keeps its time.' if clean and M['share'] > .15 else 'The colours mix, because other changes in this record are stronger. Only on average is one side higher than the other.')),
                (2, '+Put all the turns on top of one another, and this is the average cycle. From its lowest point to its highest, the value changes by %s.' % n(amp, 2), L.Line((np.arange(24) + .5)/24*M['P'], fold, 'Within one cycle (%s)' % u, 'Value', 'The average cycle', band=(fold - o['err'], fold + o['err'])))], 2))
    r = o.get('rate')
    if r:
        good = r['good']; say = [(2 if not good else 3, 'One more question, if this is a core of mud or rock: how fast did it settle? At %s centimetres in a thousand years, the peaks fit the cycles of the Earth\'s orbit best.' % n(r['best'], 2) + (' None of %d noise series fitted as well, at any rate.' % r['sims'] if not good else ' But %s of %d noise series fitted as well, at one rate or another. So this is no evidence.' % (n(good), r['sims']))), (3, '+The program gives a p value for each rate by itself. But we pick the best of many rates, and so did the noise series of this film.' + (' If it is not a core, forget this number.' if not made else ''))]
        S.append(L.scene('How fast did it settle?', tag, L.Line(r['R'], r['C'], 'Centimetres in a thousand years', 'Match with the orbit', 'Many trial rates', logx=True, fill=True, marks=[(r['best'], r['top'], '%s cm' % n(r['best'], 2))]), say, 2 if not good else 3))
    if o.get('net'):
        per, prob, det = o['net']; T0 = o['T']; det = [d for d in det if d['period'] < T0/3.]; hit = sum(any(c['f0']*.94 < 1/d['period'] < c['f1']*1.06 for c in C) for d in det); d = len(det)
        if m and m['share'] > .97: det = None                        # a tone without any noise: nothing that the network has practised
        elif not d: t = 'It sees no cycle in this record.' + (' So here it disagrees with the test above. It is careful, and it misses weak ones.' if C else ' It agrees with the test above.')
        elif not C: t = 'It names %s. But nothing passed the test above, so take that as a hint, not as a proof.' % ('one cycle' if d == 1 else L.count(d, 'cycle'))
        else: t = ('It names one cycle, and it is among those that passed the test above.' if hit else 'It names one cycle, but not one that passed the test above.') if d == 1 else 'It names %s cycles. %s passed the test above.' % (n(d), 'All of them' if hit == d else 'None of them' if not hit else 'One of them' if hit == 1 else n(hit) + ' of them')
        if det is not None: S.append(L.scene('A second opinion', tag, L.Line(per[::-1], prob[::-1], 'Period (%s)' % u, 'Probability of a cycle', 'What the neural network says', logx=True, fill=True, yrange=(0, 1.12), marks=_apart([(a['period'], a['probability'], _short(L, a['period'], u)) for a in sorted(det, key=lambda a: -a['probability'])[:5]], float(per.min()), float(per.max()))), [(2, 'The program has a neural network, which practised on made-up signals. ' + t), (3, '+Its probabilities are those of its practice signals. In your kind of data they can be too high, or too low.')], 2))
    if not C: res = dict(head='no steady rhythm that this record can prove', facts=[(L.count(o['n'], 'sample'), 'in the series'), ('no cycle', 'above the limit of chance')])
    elif not firm: res = dict(head='something changed, but no steady rhythm is proven', facts=[(L.count(o['n'], 'sample'), 'in the series'), (n(len(C)), 'above the limit of chance'), ('none', 'in both halves')])
    else:
        own = [c for c in firm if c is M or not (sure and c.get('tone'))]; k = len(firm) - len(own); b = M; f = '%s to %s' % (_short(L, o['ends'][0], u), _short(L, o['ends'][1], u)) if o['drift'] else _short(L, b['P'], u, 3 if rel(b) < .01 else 2); w = ' that you may believe' + ('' if not k else ', with its overtones' if len(own) == 1 and k > 1 else ', with an overtone' if len(own) == 1 else '. The others are overtones')
        res = dict(head=('one rhythm' if len(own) == 1 else '%s rhythms' % n(len(own))) + w, facts=[(L.count(o['n'], 'sample'), 'in the series'), (n(len(own)), 'clear in both halves' + (', and %s' % L.count(k, 'overtone') if k else '')), (f, 'the strongest' if len(own) > 1 else 'its period'), (n(100*b['share'], 2) + '%', 'of all the ups and downs')])
    return S, res
def _periods(L, P, u, sig):
    """'46, 38 and 19 centimetres': neighbours with the same unit share its name"""
    w = [_q(L, p, u, s) for p, s in zip(P, sig)]; e = [q.split(' ', 1)[1] for q in w]; return L_join([q.split(' ', 1)[0] if i + 1 < len(w) and e[i + 1] == e[i] else q for i, q in enumerate(w)])
def L_join(q): return q[0] if len(q) == 1 else ', '.join(q[:-1]) + ' and ' + q[-1]
def _interf(win):
    """the interferogram that is loaded: carrier, height map, and whether the map can be trusted"""
    G = _mod(win); a = np.asarray(win.img, float); key = (id(win.img), a.shape, float(win.fr_lambda.value()), win.fr_double.isChecked(), float(win.fr_bw.value()))
    if _KEEP.get('ki') == key: return _KEEP['i']
    k = int(math.ceil(max(a.shape)/700.)); o = dict(shape=a.shape, each=k); b = a[:a.shape[0]//k*k, :a.shape[1]//k*k].reshape(a.shape[0]//k, k, a.shape[1]//k, k).mean((1, 3)) if k > 1 else a; o['img'] = b
    if min(b.shape) < 32 or float(b.std()) < 1e-6: o['bad'] = 'small' if min(b.shape) < 32 else 'plain'; _KEEP['ki'], _KEEP['i'] = key, o; return o
    r = G.fringes.takeda_2d(b, bw_frac=float(win.fr_bw.value()) + .2); cy, cx = r['carrier']; f = math.hypot(cy, cx); o['per'] = k/f if f else 0.; o['ang'] = math.degrees(math.atan2(cy, cx)); o['many'] = abs(cx)*b.shape[1] + abs(cy)*b.shape[0]; F = np.abs(np.fft.fft2((b - b.mean())*np.outer(np.hanning(b.shape[0]), np.hanning(b.shape[1]))))**2; ky, kx = np.meshgrid(np.fft.fftfreq(b.shape[0]), np.fft.fftfreq(b.shape[1]), indexing='ij'); R = np.hypot(ky, kx); side = np.hypot(ky - cy, kx - cx) < .5*f; other = (R > .5*f) & ~side & ~(np.hypot(ky + cy, kx + cx) < .5*f); o['clear'] = float(2*F[side].sum()/max(2*F[side].sum() + F[other].sum(), 1e-300)); w = r['wrapped']; d = lambda p: (p + np.pi) % (2*np.pi) - np.pi; e = max(4, min(b.shape)//16); s = (slice(e, -e),)*2
    q = np.abs(d(np.diff(w, axis=1))[:-1] + d(np.diff(w, axis=0))[:, 1:] - d(np.diff(w, axis=1))[1:] - d(np.diff(w, axis=0))[:, :-1]) > 1; o['breaks'] = int(q[s].sum()); h = G.fringes.phase_to_opd(r['phase'], float(win.fr_lambda.value()), win.fr_double.isChecked())[s]; o['h'] = h - np.median(h); o['e'] = e*k; o['pv'] = float(np.percentile(h, 99.9) - np.percentile(h, .1)); o['rms'] = float(h.std()); o['lam'] = float(win.fr_lambda.value()); o['double'] = win.fr_double.isChecked()
    o['bad'] = 'noise' if o['clear'] < .35 or o['many'] < 3 else 'broken' if o['breaks'] > 0 else ''; _KEEP['ki'], _KEEP['i'] = key, o; return o
def _image(L, win, made):
    o = _interf(win); n = L.num; tag = ('SIM', 'a demonstration of the program: made-up stripes') if made else ('DATA', 'the picture that is loaded'); H, W = o['shape']; S = []; pic = L.Heat(o['img'], (0, W), (0, H), 'Pixels', 'Pixels', 'Brightness', 'The picture of the stripes', cmap='grey'); a = 'height' if o.get('double') else 'path of the light'
    say = [(1, ('This picture of stripes is made up: a demonstration of the program. It is ' if made else 'This is the picture that is loaded. It is ') + '%s pixels wide and %s high.' % (n(W, 5), n(H, 5)))]
    if o['bad'] in ('small', 'plain'): S.append(L.scene('Stripes', tag, pic, say + [(1, 'There are no stripes to measure in it.' if o['bad'] == 'plain' else 'That is too small to measure stripes in it.')])); return S, dict(head='no stripes to measure', facts=[('no stripes', 'in the picture')])
    if o['bad'] == 'noise': S.append(L.scene('Stripes', tag, pic, say + [(1, 'No clear set of stripes stands out in it. The program would still draw a map of heights, but it would mean nothing. The method needs several stripes, all running roughly the same way.')])); return S, dict(head='no clear stripes', facts=[('no clear stripes', 'in the picture')])
    say.append((1, '+About %s stripes cross it, one every %s pixels. A stripe is a line of equal distance: from one to the next, the path of the light changes by exactly one wave.' % (n(o['many'], 2), n(o['per'], 3)))); S.append(L.scene('Stripes', tag, pic, say)); w = o['pv']*(2 if o['double'] else 1)/o['lam']
    if o['bad'] == 'broken': say = [(1, 'The program follows the shift of the stripes, and turns it into a map. But in %s the stripes break off or run into each other, and there no method of this kind can count them. So do not trust the jumps in this map.' % ('one place' if o['breaks'] == 1 else '%s places' % n(o['breaks'], 2)))]
    else: say = [(1, 'The program follows the shift of the stripes, and turns it into %s. Without the tilt, the map spans %s nanometres. That is %s of one wave of the light.' % ('height' if o['double'] else 'the path of the light', n(o['pv'], 3), '%s%%' % n(100*w, 2) if w < 1.2 else n(w, 2) + ' times the length') if w < 1.2 else 'The program follows the shift of the stripes, and turns it into %s. Without the tilt, the map spans %s nanometres, or %s waves of the light.' % ('height' if o['double'] else 'the path of the light', n(o['pv'], 3), n(w, 2))), (2, '+On average it departs from a flat plane by %s nanometres. The outermost pixels are left out, because the method is weak at the edges.' % n(o['rms'], 2))]
    say.append((2, '+All this rests on the wavelength that is typed in the program: %s nanometres. %s' % (n(o['lam'], 5), 'Double pass is ticked, so the numbers are heights of the surface.' if o['double'] else 'Double pass is not ticked. If the light was reflected by a mirror, the true heights are half of these numbers.')))
    z = o['h']; S.append(L.scene('From stripes to nanometres', tag, L.Surface(z, (o['e'], W - o['e']), (o['e'], H - o['e']), 'Pixels', 'Pixels', 'Height (nm)' if o['double'] else 'Path (nm)', caption='The map without its tilt', spin=(-68, -36), lim=(float(np.percentile(z, .5)), float(np.percentile(z, 99.8)))), say)); return S, dict(head='a map with broken places' if o['bad'] else 'a clear set of stripes', facts=[(n(o['many'], 2), 'stripes across the picture'), (n(o['pv'], 3) + ' nm', 'span of the map' if not o['bad'] else 'span of the map, with its jumps')])
def _results(L, win):
    a, b = getattr(win, 'y', None) is not None, getattr(win, 'img', None) is not None
    if not a and not b: raise L.NoData('Open a data file first (File, Open data), or press one of the demonstration buttons on the Data tab.')
    made = _made(win); S, R = [], []
    if a: s, r = _series(L, win, 'series' in made); S += s; R.append(r)
    if b: s, r = _image(L, win, 'image' in made); S += s; R.append(r)
    if a and R[0]['head'] not in ('too short to test', 'nothing but a trend'): S.append(L.scene('How far can we trust it?', ('PROG', 'the limits of these numbers'), L.Cards([('Noise', ['Judged from the', 'neighbouring', 'frequencies']), ('Not seen', ['Cycles that come back', 'fewer than four times']), ('Not known', ['The cause', 'The dates', 'What you expected'])]), [
        (1, 'Take these numbers for what they are. The test knows ordinary noise. Steps and gaps are not ordinary noise, and they can look like a rhythm. And a rhythm is not yet a cause.'), (3, '+Try another way of removing the trend, and look again. What stays is worth keeping.')], 2))
    F = sum([r['facts'] for r in R], [])[:6]; S.append(L.scene('In short', ('SIM' if (not a or 'series' in made) and (not b or 'image' in made) else 'DATA', 'made-up data' if made else 'measured in the loaded data') if len(made) in (0, a + b) else ('PROG', 'loaded data and a demonstration'), L.Facts(F), [(2, 'In short: %s.' % ', and '.join(r['head'] for r in R))], 3)); return S

def _button(win, click):
    """the button goes to the right of the tabs, where it can be seen from every step; the Help menu has it too"""
    W, C, G = (sys.modules['PySide6.' + q] for q in ('QtWidgets', 'QtCore', 'QtGui')); b = W.QPushButton('Make a film…'); b.setToolTip('Makes a narrated film of the program, or of the results of your data'); b.clicked.connect(lambda _=0: click()); win.tabs.setCornerWidget(b, C.Qt.TopRightCorner); b.show()
    for m in win.menuBar().actions():
        if m.text().replace('&', '') == 'Help' and m.menu(): x = G.QAction('Make a &film…', win); x.triggered.connect(lambda _=0: click()); m.menu().insertAction(m.menu().actions()[2], x); break
    return b
def pack(L):
    return dict(name='CycleLab', version='V0.2 BETA', tagline='Is that rhythm real?', credits='MIT licence. Independent code after Thomson 1982, Mann & Lees 1996, Lomb 1976, Scargle 1982, Torrence & Compo 1998, Li et al. 2018, Takeda et al. 1982', near=['Manual'], button=_button,
        hint='For a film of results, open a data file first, or press a demonstration button on the Data tab.', tour=lambda win: _tour(L, win), results=lambda win: _results(L, win),
        opening={'tour': [(1, 'A clock ticks, and nobody doubts the rhythm. But most rhythms in nature are hidden in noise, and noise is very good at imitating them.'), (2, 'This is CycleLab, from Lichfield Radio Observatory. It looks for cycles that repeat, in rocks, in radio signals, in stripes of light. And it asks the hard question: is that rhythm real?')],
                 'results': [(1, 'Look at clouds for long enough, and you will see faces. Look at numbers for long enough, and you will see rhythms. This film asks which of them are really there.')]},
        closing={'tour': [(1, 'CycleLab is amateur-made, and always a beta. Try the demonstrations first, where the answer is known, and check anything important in another way.'), (2, 'Then open your own data, and listen for the clock.')],
                 'results': [(1, 'That is what these numbers can say. The program is amateur-made, and always a beta. Check anything important in another way.')]},
        bridge=[(1, 'So much for the program. Now, the data that are loaded in it.')])
