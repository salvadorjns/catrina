"""Start the CATRINA interface: theme, splash screen, main window."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("PYTHONUTF8", "1")          # child processes (engine) read and write UTF-8 everywhere


def _crash_log_dir():
    from pathlib import Path
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else None
    d = Path(base) / "CATRINA" if base else Path.home() / ".catrina"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _install_excepthook():
    """Unexpected errors are written to crash.log and shown in a window instead of closing CATRINA
    silently (important when it is started without a console, e.g. from the desktop icon)."""
    import traceback

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            with open(_crash_log_dir() / "crash.log", "a", encoding="utf-8") as fh:
                import time
                fh.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}")
        except OSError:
            pass
        sys.__stderr__ and sys.__stderr__.write(text)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None:
                QMessageBox.critical(None, "CATRINA — unexpected error",
                                     f"{etype.__name__}: {value}\n\nCATRINA keeps running. The details were saved in "
                                     f"{_crash_log_dir() / 'crash.log'}; please send that file to the developers.")
        except Exception:
            pass
    sys.excepthook = hook


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    # 'catrina h2.cin' runs a CATRINA input file (like 'orca h2.inp'); 'catrina --edit h2.cin' opens it in the window
    if len(argv) >= 2 and argv[1].lower().endswith((".cin", ".cin.yaml", ".cin.yml", ".cin.json")) and "--edit" not in argv:
        from catrina import inputfile
        return inputfile.main(argv[1:])
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    import catrina
    from catrina.gui import theme
    from catrina.settings import Settings

    _install_excepthook()
    app = QApplication(argv)
    app.setApplicationName(catrina.NAME)
    app.setApplicationVersion(catrina.__version__)
    app.setOrganizationName("CATRINA")
    app.setDesktopFileName("catrina")             # matches catrina.desktop (taskbar icon on Wayland)
    app.setWindowIcon(theme.app_icon())
    settings = Settings()
    c = theme.apply_theme(app, settings.theme)

    # splash: an animated parade of calaveritas, each one honouring a Mexican scientist
    splash = None
    if os.environ.get("CATRINA_NO_SPLASH") != "1":
        try:
            from catrina.gui.calavera import CalaveraSplash
            splash = CalaveraSplash(c, catrina.NAME, f"{catrina.MEANING} · v{catrina.__version__}")
            splash.show()
            splash.showMessage("Loading the 3D viewer…")
            for _ in range(8):
                app.processEvents()
        except Exception:                          # QtSvg missing or a drawing problem: start without splash
            splash = None

    from catrina.gui.main_window import MainWindow
    win = MainWindow()
    for a in argv[1:]:
        from catrina import wavefunction_io as _W
        if _W.is_readable(a) and not os.path.isdir(a):
            QTimer.singleShot(400, lambda a=a: win.run_dialog([a]))
        elif os.path.isdir(a):
            QTimer.singleShot(400, lambda a=a: win.open_results(a))
    if splash is None:
        win.show()
    else:
        splash.finish_when_ready(win, win.show)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
