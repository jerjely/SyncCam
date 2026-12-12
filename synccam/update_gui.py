"""Update check in the window: the version label next to the tabs, the "update available" dialog and
"Update now" (download with a progress window, then install). The logic is in updater.py."""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from typing import Callable, Dict, Optional

from PySide6.QtCore import QObject, QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
                               QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from . import updater

SKIP_KEY = "update/skip_version"
HIGHLIGHT = "#b45309"


def log_update(msg: str) -> None:
    """Append to update.log in the app's settings folder (never in the program folder)."""
    try:
        from .probe import config_dir
        with open(os.path.join(config_dir(), "update.log"), "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg.rstrip() + "\n")
    except Exception:
        pass


class UpdateDialog(QDialog):
    """'SyncCam X is available - you have Y' with Update now / Later / Skip this version."""

    def __init__(self, parent, new: str, kind: str):
        super().__init__(parent)
        self.setWindowTitle("Update available")
        self.choice = "later"
        v = QVBoxLayout(self)
        title = QLabel(f"<b>{APP_NAME} {new} is available</b> - you have {__version__}.")
        title.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(title)
        if kind == "installer":
            how = ("<i>Update now</i> downloads it and installs it over this version. Your settings, recordings and "
                   "treadmill calibration are kept. A recording in progress is stopped and saved first.")
        elif kind == "source":
            how = ("<i>Update now</i> downloads the new source and puts it in place of this one (the old one is "
                   "kept as <i>synccam.previous</i>), then restarts SyncCam. Settings and recordings are kept.")
        else:
            how = ("There is no installer for this computer in the release: <i>Download</i> opens the release page.")
        text = QLabel(how)
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.RichText)
        text.setMinimumWidth(420)
        v.addWidget(text)
        row = QHBoxLayout()
        self.skip_btn = QPushButton("Skip this version")
        self.skip_btn.clicked.connect(lambda: self._done("skip"))
        row.addWidget(self.skip_btn)
        row.addStretch(1)
        self.later_btn = QPushButton("Later")
        self.later_btn.clicked.connect(lambda: self._done("later"))
        row.addWidget(self.later_btn)
        self.update_btn = QPushButton("Update now" if kind != "page" else "Download")
        self.update_btn.setObjectName("primary")
        self.update_btn.setDefault(True)
        self.update_btn.clicked.connect(lambda: self._done("update"))
        row.addWidget(self.update_btn)
        v.addLayout(row)

    def _done(self, choice: str) -> None:
        self.choice = choice
        self.accept()


class ProgressDialog(QDialog):
    def __init__(self, parent, new: str):
        super().__init__(parent)
        self.setWindowTitle(f"Updating {APP_NAME}")
        self.setModal(True)
        self.cancel_requested = False
        v = QVBoxLayout(self)
        self.label = QLabel(f"Downloading {APP_NAME} {new}...")
        self.label.setMinimumWidth(420)
        v.addWidget(self.label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        v.addWidget(self.bar)
        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel)
        row.addWidget(self.cancel_btn)
        v.addLayout(row)
        self.new = new

    def _cancel(self) -> None:
        self.cancel_requested = True
        self.cancel_btn.setEnabled(False)
        self.label.setText("Cancelling...")

    def set_progress(self, done: int, total: int) -> None:
        mb = done / 1e6
        if total:
            self.bar.setRange(0, 100)
            self.bar.setValue(int(done * 100 / total))
            self.label.setText(f"Downloading {APP_NAME} {self.new}... {mb:.0f} MB of {total / 1e6:.0f} MB")
        else:
            self.bar.setRange(0, 0)                           # size unknown: busy bar
            self.label.setText(f"Downloading {APP_NAME} {self.new}... {mb:.0f} MB")


class UpdateManager(QObject):
    """Owns the version label and runs checks and updates for one main window."""
    _checked = Signal(object, bool)          # (release dict or None, manual)
    _progress = Signal(int, int)
    _downloaded = Signal(str)
    _failed = Signal(str)

    def __init__(self, window, settings: QSettings, label: QPushButton):
        super().__init__(window)
        self.win = window
        self.settings = settings
        self.label = label
        self.release: Optional[Dict] = None
        self.dialog: Optional[UpdateDialog] = None
        self.progress: Optional[ProgressDialog] = None
        self._pending: Optional[Dict] = None
        # replaceable for the self-test (no network, no message boxes, no installer)
        self.fetch: Callable[[], Optional[Dict]] = updater.latest_release
        self.download: Callable = updater.download_file
        self.inform: Callable[[str, str], None] = lambda title, text: QMessageBox.information(self.win, title, text)
        self.ask: Callable[[str, str], bool] = lambda title, text: (
            QMessageBox.question(self.win, title, text) == QMessageBox.StandardButton.Yes)
        self.open_url: Callable[[str], None] = lambda url: QDesktopServices.openUrl(QUrl(url))
        self.launch: Callable = updater.launch_detached
        self.quit: Callable[[], None] = lambda: QApplication.instance().quit()
        self.frozen: Callable[[], bool] = updater.is_frozen
        self.pkg_dir: Optional[str] = None
        self.label.setText(f"v{__version__}")
        self.label.setToolTip("Check for a newer version of SyncCam")
        self.label.clicked.connect(lambda _c=False: self.check(manual=True))
        self._checked.connect(self._on_checked)
        self._progress.connect(self._on_progress)
        self._downloaded.connect(self._on_downloaded)
        self._failed.connect(self._on_failed)

    # ------------------------------------------------------------------ checking
    def check(self, manual: bool = False) -> None:
        """Ask GitHub in a background thread; the answer comes back on the GUI thread."""
        if manual:
            self.label.setText(f"v{__version__} · checking...")

        def work():
            try:
                res = self.fetch()
            except Exception:
                res = None
            self._checked.emit(res, manual)
        threading.Thread(target=work, name="update-check", daemon=True).start()

    def _show_label(self) -> None:
        r = self.release
        if r and updater.is_newer(r["version"]):
            self.label.setText(f"v{__version__} · ⬆ {r['version']} available")
            self.label.setStyleSheet(f"color: {HIGHLIGHT}; font-weight: 600; border: none; padding: 2px 6px;")
        else:
            self.label.setText(f"v{__version__}")
            self.label.setStyleSheet("color: #5a6482; border: none; padding: 2px 6px;")

    def _on_checked(self, res: Optional[Dict], manual: bool) -> None:
        if res is not None:
            self.release = res
        self._show_label()
        if res is None:
            if manual:
                self.inform("Updates", "Could not reach GitHub to check for updates (offline?).")
            return
        new = res["version"]
        if not updater.is_newer(new):
            if manual:
                self.inform("Updates", f"{APP_NAME} {__version__} is the latest version.")
            return
        if not manual and str(self.settings.value(SKIP_KEY, "")) == new:
            return                                        # skipped: only the label shows it
        self.offer(res)

    def offer(self, res: Dict) -> UpdateDialog:
        new = res["version"]
        asset = updater.pick_asset(res["assets"], frozen=self.frozen())
        kind = updater.update_kind(asset, frozen=self.frozen())
        d = UpdateDialog(self.win, new, kind)
        self.dialog = d

        def chosen(_r=None):
            if d.choice == "skip":
                self.settings.setValue(SKIP_KEY, new)
            elif d.choice == "update":
                if kind == "page":
                    self.open_url(res["page"])
                else:
                    self.start_update(res, asset, kind)
        d.finished.connect(chosen)
        d.open()
        return d

    # ------------------------------------------------------------------ updating
    def start_update(self, res: Dict, asset: Optional[Dict], kind: str) -> None:
        new = res["version"]
        folder = updater.download_folder()
        if kind == "installer":
            url, dest, size = asset["url"], os.path.join(folder, asset["name"]), asset.get("size") or 0
        else:
            url = updater.SOURCE_ZIP.format(version=new)
            dest, size = os.path.join(folder, f"SyncCam-{new}-source.zip"), 0
        self._pending = {"res": res, "asset": asset, "kind": kind, "new": new}
        p = ProgressDialog(self.win, new)
        self.progress = p
        p.open()

        def work():
            try:
                path = self.download(url, dest, lambda d, t: self._progress.emit(d, t), size,
                                     cancelled=lambda: p.cancel_requested)
                self._downloaded.emit(path)
            except Exception as exc:
                self._failed.emit(str(exc) or type(exc).__name__)
        threading.Thread(target=work, name="update-download", daemon=True).start()

    def _on_progress(self, done: int, total: int) -> None:
        if self.progress is not None:
            self.progress.set_progress(done, total)

    def _close_progress(self) -> bool:
        cancelled = bool(self.progress and self.progress.cancel_requested)
        if self.progress is not None:
            self.progress.close()
            self.progress = None
        return cancelled

    def _on_failed(self, err: str) -> None:
        cancelled = self._close_progress()
        if cancelled:
            return
        log_update(f"update to {self._pending and self._pending['new']} failed: {err}")
        page = (self._pending or {}).get("res", {}).get("page", updater.RELEASES_PAGE)
        if self.ask("Update", f"The update could not be downloaded ({err[:150]}).\n\nOpen the download page instead?"):
            self.open_url(page)

    def _on_downloaded(self, path: str) -> None:
        if self._close_progress():
            return
        job = self._pending or {}
        new, kind = job.get("new"), job.get("kind")
        try:
            if kind == "source":
                backup = updater.install_source(path, new, self.pkg_dir)
                log_update(f"source updated to {new}; previous kept in {backup}")
                self.inform("Update", f"{APP_NAME} {new} is in place. SyncCam saves what is open and restarts now.")
                if not self._close_window():
                    self.inform("Update", f"{APP_NAME} {new} starts the next time you open it.")
                    return
                self.launch(updater.restart_command())
                self.quit()
                return
            if self._platform_is_windows(path):
                self.inform("Update", f"{APP_NAME} closes now; the installer puts in {new} and starts it again. "
                                      "This takes about a minute.")
            else:
                self.inform("Update", f"{APP_NAME} closes now and the Installer opens with version {new}: click "
                                      "Continue / Install (it may ask for your Mac password), then open SyncCam again.")
            if not self._close_window():
                return                                    # the person kept the app open: no install
            plat = "win32" if path.lower().endswith(".exe") else "darwin"     # setup .exe or .pkg
            self.launch(updater.installer_command(path, plat))
            self.quit()
        except Exception as exc:
            log_update(f"installing {new} failed: {traceback.format_exc()}")
            page = job.get("res", {}).get("page", updater.RELEASES_PAGE)
            if self.ask("Update", f"The update could not be installed ({str(exc)[:150]}).\n\n"
                                  "Open the download page instead?"):
                self.open_url(page)

    @staticmethod
    def _platform_is_windows(path: str) -> bool:
        return path.lower().endswith(".exe")

    def _close_window(self) -> bool:
        """The window's normal close (asks about a recording, saves settings, stops the hardware).
        False when the person cancelled."""
        ok = self.win.close()
        return bool(ok) and not self.win.isVisible()


def make_version_label() -> QPushButton:
    b = QPushButton(f"v{__version__}")
    b.setFlat(True)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setStyleSheet("color: #5a6482; border: none; padding: 2px 6px;")
    return b
