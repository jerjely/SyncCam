"""Update check and download (no Qt here; the dialogs are in update_gui.py).

At start-up the app asks GitHub for the newest release in a background thread. "Update now" downloads:
- the built app: the installer for this computer (Windows setup .exe, Mac .pkg for this processor);
- running from the Python source: the source of that release (zip of the tag), which replaces the
  `synccam` package folder (the old one is kept as `synccam.previous`).
Settings and recordings live outside the program folder and are not touched.
"""
from __future__ import annotations

import json
import os
import platform as _platform
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from typing import Callable, Dict, List, Optional

from ._version import __version__

REPO = "jerjely/SyncCam"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
SOURCE_ZIP = f"https://github.com/{REPO}/archive/refs/tags/v{{version}}.zip"
NO_CHECK_ENV = "SYNCCAM_NO_UPDATE_CHECK"
PACKAGE = "synccam"


def version_tuple(v: str) -> tuple:
    """'v2.10.0' -> (2, 10, 0); '0.0.0-dev' -> (0, 0, 0). Compares as numbers (2.10 > 2.9)."""
    nums = [int(x) for x in re.findall(r"\d+", str(v))[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def is_newer(new: str, current: str = __version__) -> bool:
    return version_tuple(new) > version_tuple(current)


def check_disabled(argv: Optional[List[str]] = None) -> bool:
    argv = sys.argv if argv is None else argv
    return bool(os.environ.get(NO_CHECK_ENV)) or "--selftest" in argv


def _ssl_context():
    import ssl
    try:
        import certifi
        if os.path.exists(certifi.where()):
            return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    return ssl.create_default_context()


def _open(url: str, timeout: float, accept: str = "*/*"):
    req = urllib.request.Request(url, headers={"User-Agent": f"SyncCam/{__version__}", "Accept": accept})
    if url.startswith("file:"):
        return urllib.request.urlopen(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def parse_release(data: dict) -> Optional[Dict]:
    """GitHub's release JSON -> {version, page, notes, assets[{name, url, size}]}; None for a draft or
    pre-release or without a version tag."""
    if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
        return None
    tag = str(data.get("tag_name") or "")
    if not re.search(r"\d", tag):
        return None
    assets = [{"name": a.get("name", ""), "url": a.get("browser_download_url", ""), "size": int(a.get("size") or 0)}
              for a in data.get("assets") or [] if a.get("browser_download_url")]
    return {"version": tag.lstrip("vV"), "page": data.get("html_url") or RELEASES_PAGE,
            "notes": data.get("body") or "", "assets": assets}


def latest_release(timeout: float = 6.0, url: str = RELEASES_API) -> Optional[Dict]:
    """The newest release, or None when offline / GitHub not reachable / anything goes wrong."""
    try:
        with _open(url, timeout, "application/vnd.github+json") as r:
            return parse_release(json.loads(r.read().decode("utf-8")))
    except Exception:
        return None


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def pick_asset(assets: List[Dict], frozen: Optional[bool] = None, plat: Optional[str] = None,
               machine: Optional[str] = None) -> Optional[Dict]:
    """The release file for this computer: Windows setup .exe, or the Mac .pkg for this processor.
    None when running from the Python source (the source zip is used instead) or nothing fits (Linux)."""
    frozen = is_frozen() if frozen is None else frozen
    plat = sys.platform if plat is None else plat
    machine = (_platform.machine() if machine is None else machine).lower()
    if not frozen:
        return None
    if plat.startswith("win"):
        def want(n): return n.lower().endswith(".exe") and "windows" in n.lower()
    elif plat == "darwin":
        arm = machine in ("arm64", "aarch64")

        def want(n):
            return n.endswith(".pkg") and (("AppleSilicon" in n or "arm64" in n) if arm
                                           else ("Intel" in n or "x86_64" in n))
    else:
        return None
    return next((a for a in assets if want(a.get("name", ""))), None)


def update_kind(asset: Optional[Dict], frozen: Optional[bool] = None) -> str:
    """'installer' (built app, file found), 'source' (running from Python) or 'page' (open the page)."""
    frozen = is_frozen() if frozen is None else frozen
    if not frozen:
        return "source"
    return "installer" if asset is not None else "page"


def download_folder() -> str:
    d = os.path.join(tempfile.gettempdir(), "SyncCamUpdate")
    os.makedirs(d, exist_ok=True)
    return d


def download_file(url: str, dest: str, progress: Optional[Callable[[int, int], None]] = None,
                  expected_size: int = 0, timeout: float = 30.0,
                  cancelled: Optional[Callable[[], bool]] = None) -> str:
    """Download to dest (first to dest.part); progress(done, total). Checks the size when known."""
    part = dest + ".part"
    try:
        with _open(url, timeout, "application/octet-stream") as r, open(part, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0) or expected_size
            done = 0
            while True:
                if cancelled and cancelled():
                    raise IOError("cancelled")
                block = r.read(256 * 1024)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                if progress:
                    progress(done, total)
        size = os.path.getsize(part)
        if expected_size and size != expected_size:
            raise IOError(f"incomplete download ({size} of {expected_size} bytes)")
        os.replace(part, dest)
        return dest
    except BaseException:
        try:
            os.remove(part)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------ running from the Python source
def package_dir() -> str:
    """The folder of the running synccam package."""
    return os.path.dirname(os.path.abspath(__file__))


def install_source(zip_path: str, new: str, pkg_dir: Optional[str] = None) -> str:
    """Put the synccam package from a release source zip in place of the running one.

    Checks every .py file compiles, stamps the version (the source keeps "0.0.0-dev"; the release build
    writes the tag's version), keeps the old package as synccam.previous. Returns the backup folder."""
    pkg_dir = pkg_dir or package_dir()
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        roots = {n.split("/")[0] for n in names if "/" in n}
        prefix = next((f"{r}/{PACKAGE}/" for r in roots if f"{r}/{PACKAGE}/__init__.py" in names), None)
        if prefix is None:
            raise IOError("the download has no synccam package")
        stage = tempfile.mkdtemp(prefix="synccam_new_")
        new_pkg = os.path.join(stage, PACKAGE)
        for n in names:
            if not n.startswith(prefix) or n.endswith("/") or "__pycache__" in n:
                continue
            rel = n[len(prefix):]
            dst = os.path.join(new_pkg, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(n) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
    for root, _dirs, files in os.walk(new_pkg):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(root, f)
                with open(p, encoding="utf-8") as fh:
                    compile(fh.read(), p, "exec")          # SyntaxError stops the update here
    vfile = os.path.join(new_pkg, "_version.py")
    with open(vfile, "w", encoding="utf-8") as fh:
        fh.write("# Written by the update (version of the release).\n" f'__version__ = "{new}"\n')
    with open(vfile, encoding="utf-8") as fh:
        if f'"{new}"' not in fh.read():
            raise IOError(f"the downloaded source is not version {new}")
    backup = pkg_dir + ".previous"
    if os.path.isdir(backup):
        shutil.rmtree(backup, ignore_errors=True)
    os.replace(pkg_dir, backup)
    try:
        shutil.move(new_pkg, pkg_dir)
    except Exception:
        os.replace(backup, pkg_dir)                         # put the old one back
        raise
    shutil.rmtree(stage, ignore_errors=True)
    return backup


def restart_command(argv: Optional[List[str]] = None) -> List[str]:
    """How to start the app again from source with the same arguments."""
    argv = sys.argv if argv is None else argv
    return [sys.executable, "-m", PACKAGE] + list(argv[1:])


def installer_command(path: str, plat: Optional[str] = None) -> List[str]:
    plat = sys.platform if plat is None else plat
    if plat.startswith("win"):
        return [path, "/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS"]
    return ["open", path]


def launch_detached(cmd: List[str]) -> None:
    import subprocess
    if sys.platform.startswith("win"):
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(cmd, close_fds=True, creationflags=flags)
    else:
        subprocess.Popen(cmd, close_fds=True, start_new_session=True)
