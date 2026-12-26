# CycleLab V0.2 BETA 251226

Andrew Thornett, Lichfield Radio Observatory, astronomy.me.uk. Problems, wrong results and ideas: contact@astronomy.me.uk

> CycleLab is amateur-produced software and permanently a BETA: no version is ever declared final. It is supplied free of charge and "as is", without guarantees of any kind, including any guarantee that its results are correct. The author accepts no liability for any loss or damage. Its security is not guaranteed. You use it at your own risk. Please report problems and wrong results to contact@astronomy.me.uk, with the version number.

A desktop program (Python + PySide6) for finding and analysing periodic signals:
Milankovitch cycles in sedimentary records, interferometer fringes, and any other
quasi-periodic data. It also includes a neural network that learns to recognise real
cycles from your own labelled data.

## Download

The [latest release](../../releases/latest) has everything in one ZIP. Unzip it and follow "To install on another machine" below. It needs Python 3.

## Start

Double-click `CycleLab.bat`, or run:

```powershell
.\.venv\Scripts\python.exe run.py
```

To install on another machine: `python -m venv .venv`, then
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

A full user manual is built in: press **F1** (opens at the section for the current tab) or use
**Help > User manual**. Its source is `cyclelab/manual.html`. The same manual is there as a Word document
(`CycleLab_Manual_V0.2_251226.docx`, also in the Help menu).

## New in V0.2 (25 December 2026)

New: Make a film. The program makes a narrated film of itself (a tour), of the results of the data that is loaded, or of both, in a length that you choose, with two synthesised voices. New too: the manual as a Word
document, the name of the author, and the disclaimer. The calculations are unchanged.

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

## Making a film

The program can make a narrated film (.mp4) that you can show at a meeting, put on a website or send to a friend. Press "Make a film…" (at the right of the row of tabs, and in the Help menu).

1. Choose the film: a tour of the program, the results of the data series and the interferogram that are loaded, or both, one after the other.
2. Choose the length: about 2, 5, 10 or 15 minutes, or everything there is to say. The line below the choice tells you how long the film will really be: if there is less to say than you asked for, the film is shorter. It is never padded.
3. Choose the picture size, and whether you want captions in the picture and quiet background music. The music is made by the program, so no copyright is involved.
4. Press "Read the words" to read the whole script before you make the film.
5. Press "Make the film". You can go on using the program meanwhile. "Stop" ends the work without a film. When it is finished, "Watch it" plays the film.

Two synthesised voices, a woman and a man, take turns. The words of the results film are written afresh each time from the measurements in the program: other data give another film.

The tour uses the demonstration of the program and other made-up signals, in a second, hidden window. Your own data and settings are left alone.

The results film makes its own test, which is stricter than the 99% line of the Spectrum tab. It judges the noise from the neighbourhood of each frequency, and it allows for the hundreds of frequencies that are searched. A cycle counts only if pure noise would give a peak as strong, anywhere in the spectrum, no more than about once or twice in a hundred records, and if it comes back at least four times. Then the film looks for it in both halves of the record. So it may name fewer cycles than the peak table does.

A cycle whose period keeps changing can hide from this test: look at the Evolutive tab as well. Series of more than 8,192 samples are averaged in groups for the film, to save time; the film says so.

If the units are "m", the film also asks for a settling rate. It compares the best match with the best match of 40 noise series at any rate, where the p value on tab 5 is for one rate by itself.

- A coloured label in the top right corner always says what you are looking at: loaded data, simulated data, an illustration, or the program itself.
- Pictures of the program are taken from its window as it is at that moment, with your data and any file names that are visible. Look at the film before you give it to anybody.
- Nothing is sent anywhere: voices, pictures and film are made on your computer.
- A film takes roughly one to three times its own length to make, and longer on a slow or busy computer.
- A file with the same name and the ending .srt holds the subtitles. YouTube accepts it.
- It needs Windows 10 or 11 for the voices. On Linux it uses espeak-ng, if installed. Without any voice, the film has captions only.
- If FFmpeg is installed it is used. If not, Windows makes the .mp4 file itself, which takes longer.

The film maker is new and, like the whole program, a BETA. The voices are synthetic and sometimes stress a word wrongly. The commentary describes what the program measured. It cannot know what you know about your equipment: please check it.

The films are made by LRO Film Maker V1.1 by Andrew Thornett, which is part of this program. It uses NumPy (BSD licence) and Pillow (MIT-CMU licence), the voices that belong to Windows, and FFmpeg (LGPL/GPL, ffmpeg.org) if that is installed on the computer. FFmpeg is not supplied with this program.

## Tests

```powershell
.\.venv\Scripts\python.exe tests\test_engine.py
.\.venv\Scripts\python.exe tests\smoke_gui.py
.\.venv\Scripts\python.exe tests\test_film_statistics.py
```

The engine tests check every method against synthetic signals with known answers
(peak periods, envelope, sedimentation rate, fringe phase, NN detection). `test_film_statistics.py` gives the
results film pure noise of eight kinds, and signals with known cycles.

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

MIT (see `LICENSE`), copyright (c) 2026 Andrew Thornett. This is independent code, not derived from Acycle; see
`THIRD_PARTY_LICENSES.md` for dependency licences (all permissive; PySide6 is LGPL and is used
as an unmodified library).
