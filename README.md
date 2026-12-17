# CycleLab

A desktop program (Python + PySide6) for finding and analysing periodic signals:
Milankovitch cycles in sedimentary records, interferometer fringes, and any other
quasi-periodic data. It also includes a neural network that learns to recognise real
cycles from your own labelled data.

## Start

Double-click `CycleLab.bat`, or run:

```powershell
.\.venv\Scripts\python.exe run.py
```

To install on another machine: `python -m venv .venv`, then
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

A full user manual is built in: press **F1** (opens at the section for the current tab) or use
**Help > User manual**. Its source is `cyclelab/manual.html`.

## Tabs

1. **Data**: load CSV/TXT/Excel (header auto-detected), choose x and value columns, resample
   uneven data to an even step, detrend (mean, linear, polynomial, robust LOWESS) and standardise.
   Demo buttons generate a synthetic Milankovitch section and a chirped fringe profile.
2. **Spectrum**: multitaper (MTM, adaptive weights), Hann periodogram or Lomb-Scargle (for raw
   uneven data). AR(1) red-noise background (robust or classic) with 90/95/99% chi-square
   confidence levels, plus a peak table. Remember that with hundreds of frequencies, some
   noise peaks will pass the 95% level by chance.
3. **Evolutive**: sliding-window MTM or periodogram, and a Morlet wavelet with cone of influence.
4. **Filter**: Gaussian or flat-top (Taner-type) bandpass, Hilbert amplitude envelope,
   instantaneous period and cycle counting.
5. **Sed. rate / tuning**: correlates the data spectrum with an astronomical target
   (periods:weights) over trial sedimentation rates, with p-values from AR(1) surrogates. Also an
   evolutive (sliding) version, and depth-to-time conversion with a constant rate or tie points.
6. **Fringes**: load an interferogram image (or use a 1D series). Fourier-transform (Takeda)
   phase retrieval in 1D and 2D, unwrapping, carrier removal, fringe count, visibility, and
   OPD or surface height for a given wavelength.
7. **Neural network**: a multilayer perceptron that reads the spectrum relative to its red-noise
   background and outputs, per frequency, the probability of a real cycle.
   * *Pre-train* on synthetic signals (included model: `models/default_model.pkl`).
   * *Detect* cycles in the current series.
   * *Learn from your data*: type the known periods of the current series, add it as an example
     (repeat for several series), then *Fine-tune*. Each example is augmented (random crops,
     noise, reversal) and mixed with synthetic data, so the network adapts to your data without
     forgetting the general case.
   The model is scale-free (frequencies relative to Nyquist), so one model serves metres, kyr
   or pixels. Model files are Python pickles: only load ones you made or trust.

## Tests

```powershell
.\.venv\Scripts\python.exe tests\test_engine.py
.\.venv\Scripts\python.exe tests\smoke_gui.py
```

The engine tests check every method against synthetic signals with known answers
(peak periods, envelope, sedimentation rate, fringe phase, NN detection).

## Methods and references (cite these when publishing)

* Thomson, D.J. (1982). Spectrum estimation and harmonic analysis. *Proc. IEEE* 70, 1055-1096.
* Percival, D.B. & Walden, A.T. (1993). *Spectral Analysis for Physical Applications*. CUP.
* Mann, M.E. & Lees, J.M. (1996). Robust estimation of background noise and signal detection in
  climatic time series. *Climatic Change* 33, 409-445.
* Lomb, N.R. (1976) *Astrophys. Space Sci.* 39, 447; Scargle, J.D. (1982) *ApJ* 263, 835.
* Torrence, C. & Compo, G.P. (1998). A practical guide to wavelet analysis. *BAMS* 79, 61-78.
* Cleveland, W.S. (1979). Robust locally weighted regression. *JASA* 74, 829-836.
* Li, M., Kump, L.R., Hinnov, L.A. & Mann, M.E. (2018). Tracking variable sedimentation rates and
  astronomical forcing in Phanerozoic paleoclimate proxy series with evolutionary correlation
  coefficients and hypothesis testing. *EPSL* 501, 165-179.
* Takeda, M., Ina, H. & Kobayashi, S. (1982). Fourier-transform method of fringe-pattern analysis
  for computer-based topography and interferometry. *JOSA* 72, 156-160.
* Laskar, J. et al. (2004). A long-term numerical solution for the insolation quantities of the
  Earth. *A&A* 428, 261-285. (Source of the astronomical periods; the default target uses
  approximate present-day values.)

## Licence

MIT (see `LICENSE`). This is independent code, not derived from Acycle; see
`THIRD_PARTY_LICENSES.md` for dependency licences (all permissive; PySide6 is LGPL and is used
as an unmodified library).
