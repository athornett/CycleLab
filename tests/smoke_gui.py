"""Headless GUI smoke test: drives every tab with demo data. Run: python tests/smoke_gui.py"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from cyclelab import gui, ml  # noqa: E402

errors = []
QMessageBox.warning = staticmethod(lambda *a, **k: errors.append(a[2]))
QMessageBox.information = staticmethod(lambda *a, **k: errors.append(a[2]))

app = QApplication(sys.argv)
w = gui.MainWindow()


def wait(n_before):
    while len(w._workers) > 0:
        app.processEvents()
    app.processEvents()


w.demo_milankovitch()
w.compute_spectrum()
print("spectrum peaks rows:", w.peak_table.rowCount())
for i in range(3):
    w.evo_method.setCurrentIndex(i)
    w.compute_evolutive()
w.filt_plo.setValue(0.7)
w.filt_phi.setValue(1.0)
w.apply_filter()
w.filter_from_peak()
w.sed_sim.setValue(30)
w.run_sedrate()
wait(0)
print("best rate:", w.sed_rate.value())
w.run_evo_sedrate()
wait(0)
w.tie_edit.setPlainText("0, 0\n15, 750\n29.98, 1499")
w.convert_tiepoints()
w.compute_spectrum()
w.demo_milankovitch()
w.convert_constant()
print("units after conversion:", w.units(), "dx:", w.dx)
w.demo_fringe_profile()
w.demo_image()
w.analyse_1d()
w.analyse_2d()
w.fr_source.setCurrentIndex(1)
w.analyse_1d()
print("fringe info:", w.fr_info.text())

# neural network: small model, keep real default model untouched
gui.DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "_smoke_model.pkl")
w.nn_nsyn.setValue(400)
w.nn_epochs.setValue(10)
w.nn_train_base()
wait(0)
w.demo_milankovitch()
w.nn_predict()
w.nn_known.setText("8.1, 2.5, 1.9, 0.82, 0.46, 0.38")
w.nn_add_example()
w.nn_ft_epochs.setValue(5)
w.nn_finetune()
wait(0)
w.nn_predict()
os.remove(gui.DEFAULT_MODEL)

if errors:
    print("ERRORS:", errors)
    sys.exit(1)
print("GUI SMOKE TEST PASSED")
