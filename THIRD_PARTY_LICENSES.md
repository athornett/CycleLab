# Third-party software and licence notes

CycleLab's own source code (everything in `cyclelab/` and `tests/`) is original work under the
MIT licence (see `LICENSE`). It contains **no code copied from Acycle, astrochron, pyleoclim or
any other cyclostratigraphy package**; the algorithms were implemented independently from the
published scientific methods listed in `README.md`. Scientific methods themselves are not
copyrightable, but please cite the original papers when you publish results.

CycleLab is not affiliated with, or endorsed by, the authors of Acycle.

## Runtime dependencies (installed separately via pip, not bundled in this repository)

| Package | Licence | Notes |
|---|---|---|
| PySide6 / Qt for Python | LGPL-3.0 (also GPL / commercial) | Used unmodified as a dynamically imported library, which LGPL permits in software under any licence. If you ever distribute a frozen executable (PyInstaller etc.), keep PySide6/Qt as separate replaceable shared libraries, include the LGPL text and say where to get the Qt source. |
| NumPy | BSD-3-Clause | |
| SciPy | BSD-3-Clause | |
| pandas | BSD-3-Clause | |
| Matplotlib | Matplotlib License (PSF-style, BSD-compatible) | |
| scikit-learn | BSD-3-Clause | Neural network (MLPClassifier) |
| openpyxl | MIT | Excel import |
| Pillow | MIT-CMU | Draws the pictures of the films |
| FFmpeg | LGPL-2.1+/GPL-2+ | Not supplied and not needed. Used for the films if it is installed on the computer (ffmpeg.org) |

All of these permit commercial and non-commercial use. Keep their licence notices if you
redistribute them.

## Trained model files

`models/default_model.pkl` is trained by CycleLab on synthetic signals that it generates
itself, so it carries no third-party data rights. Models you fine-tune on your own data
contain copies of those data series (stored as training examples), so consider that
before sharing a model file.
