"""Shared isolation for Qt GUI tests.

Many GUI modules intentionally reuse one QApplication.  A test that leaves a
hidden top-level widget behind must not make later theme or layout tests walk
an ever-growing widget tree.

PySide6 is an optional dependency (the ``gui`` extra).  Without it, test
modules and tests that import it are reported as skipped and the remaining
tests run.
"""

from __future__ import annotations

import pytest

try:
    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None

_NEEDS_QT = "Skipped: needs PySide6 (install the gui extra)"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if (
        QApplication is None
        and report.failed
        and isinstance(collector, pytest.Module)
        and "No module named 'PySide6'" in str(report.longrepr)
    ):
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, _NEEDS_QT)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    error = call.excinfo.value if call.excinfo is not None else None
    if (
        QApplication is None
        and report.failed
        and isinstance(error, ModuleNotFoundError)
        and (error.name or "").split(".")[0] == "PySide6"
    ):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, _NEEDS_QT)


@pytest.fixture(autouse=True)
def dispose_qt_top_level_widgets_after_test():
    yield
    if QApplication is None:
        return
    app = QApplication.instance()
    if app is None:
        return
    # Delete abandoned test windows only when they do not own active work.
    # A running child QThread must remain under the application's normal close
    # guard; forcibly destroying its parent makes Qt abort the process.
    for widget in tuple(app.topLevelWidgets()):
        if any(thread.isRunning() for thread in widget.findChildren(QThread)):
            continue
        widget.hide()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
