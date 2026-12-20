#!/usr/bin/env bash
# Install a self-contained, per-user GUI from this checkout.
set -euo pipefail
trap 'printf "Installation failed (line %s). See the error above.\\n" "$LINENO" >&2' ERR
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
dest="${GDA_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/geometric-diffraction}"
bin="${GDA_BIN_DIR:-$HOME/.local/bin}"
apps="${GDA_APPS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/applications}"
python="${GDA_PYTHON:-/usr/bin/python3}"
test -f "$src/requirements/requirements-gui.txt" && test -f "$src/diffraction/gui.py" || {
  echo "Run this installer from a complete Geometric Diffraction source checkout." >&2; exit 1;
}
if ! "$python" -c 'import tkinter, ensurepip, venv, sys; assert sys.version_info >= (3,10)' 2>/dev/null; then
  command -v apt-get >/dev/null || { echo "Install Python 3.10+ with Tk and venv, then set GDA_PYTHON." >&2; exit 1; }
  elevate=()
  if (( EUID != 0 )); then
    command -v sudo >/dev/null || { echo "Ask an administrator to install python3 python3-tk python3-venv." >&2; exit 1; }
    elevate=(sudo)
  fi
  "${elevate[@]}" apt-get update
  "${elevate[@]}" apt-get install -y python3 python3-tk python3-venv
  "$python" -c 'import tkinter, ensurepip, venv, sys; assert sys.version_info >= (3,10)' || {
    echo "The selected Python does not have Tk and venv. Try GDA_PYTHON=/usr/bin/python3." >&2; exit 1;
  }
fi
mkdir -p -- "$dest" "$bin" "$apps"
dest="$(cd -- "$dest" && pwd -P)"
[[ "$dest" != "$src" && "$dest/app" != "$src" ]] || { echo "Choose an install directory outside this checkout." >&2; exit 1; }
if [[ ! -x "$dest/venv/bin/python" ]]; then
  "$python" -m venv "$dest/venv"
fi
"$dest/venv/bin/python" -m pip --disable-pip-version-check install -r "$src/requirements/requirements-gui.txt"
"$dest/venv/bin/python" - "$src" "$dest" "$bin" "$apps" <<'PY'
from pathlib import Path
import shlex, shutil, sys
src,dest,bin_dir,apps=map(Path,sys.argv[1:])
app=dest/'app'
if app.resolve()==src.resolve(): raise SystemExit('Install target resolves to the source.')
for name in ('diffraction','simulation','configs'):
    shutil.copytree(src/name,app/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
launcher=bin_dir.absolute()/'geometric-diffraction'
if launcher.is_symlink(): raise SystemExit(f'Refusing to overwrite existing symlink: {launcher}')
launcher.write_text('#!/bin/sh\ncd -- '+shlex.quote(str(app))+' || exit 1\nexec '+shlex.quote(sys.executable)+' -m diffraction.gui "$@"\n')
launcher.chmod(0o755)
exe='"'+str(launcher).replace('\\','\\\\\\\\').replace('"','\\\\"').replace('$','\\\\$').replace('`','\\\\`').replace('%','%%')+'"'
desktop=apps/'geometric-diffraction.desktop'
desktop.write_text('[Desktop Entry]\nType=Application\nName=Geometric Diffraction\nComment=Index electron diffraction in a graphical interface\nExec='+exe+'\nTerminal=false\nCategories=Science;Education;\n')
print(f'Installed. Launch “Geometric Diffraction” from the applications menu or run {shlex.quote(str(launcher))}.')
PY
