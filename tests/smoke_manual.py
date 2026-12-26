"""Headless check of the embedded manual. Run: python tests/smoke_manual.py [screenshot.png]"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication  # noqa: E402

from cyclelab import gui  # noqa: E402

app = QApplication(sys.argv)
w = gui.MainWindow()
html = open(gui.MANUAL_PATH, encoding="utf-8").read()
for idx, anchor in gui.TAB_ANCHORS.items():
    assert f'name="{anchor}"' in html, anchor
    w.tabs.setCurrentIndex(idx)
    w.show_manual(gui.TAB_ANCHORS[idx])
    app.processEvents()
    pos = w._manual.browser.verticalScrollBar().value()
    print(f"tab {idx} -> #{anchor}: scroll {pos}")
    assert idx == 0 or pos > 0
m = w._manual
m.search.setText("cone of influence")
m.find_next()
assert m.browser.textCursor().hasSelection(), "search failed"
m.search.setText("zzzz-no-such-text")
m.find_next()
assert m.status.text() == "Not found"
m.goto(None)
assert m.browser.verticalScrollBar().value() == 0
print("manual length:", len(m.browser.toPlainText()), "characters")
if len(sys.argv) > 1:
    m.goto("nn")
    app.processEvents()
    m.grab().save(sys.argv[1])
print("MANUAL SMOKE TEST PASSED")
