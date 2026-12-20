param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Geometric Diffraction'),
    [string]$PythonExe,
    [switch]$NoWinget
)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Requirement = Join-Path $Source 'requirements\requirements-gui.txt'
if (!(Test-Path -LiteralPath $Requirement) -or !(Test-Path -LiteralPath (Join-Path $Source 'diffraction\gui.py'))) {
    throw 'Run this installer from a complete Geometric Diffraction source checkout.'
}
function Find-Python {
    param([string]$Explicit)
    $probe = 'import sys,tkinter,ensurepip,venv; assert sys.version_info >= (3,10); print(sys.executable)'
    if ($Explicit) {
        try {
            $paths = & $Explicit -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $paths) { return ($paths | Select-Object -Last 1) }
        } catch { }
        return $null
    }
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($py) {
        try {
            $paths = & $py.Source -3 -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $paths) { return ($paths | Select-Object -Last 1) }
        } catch { }
    }
    $globalPython = Get-Command python.exe -ErrorAction SilentlyContinue
    $locals = Get-ChildItem (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python*\python.exe') -ErrorAction SilentlyContinue
    $pathsToTry = @($locals | Sort-Object FullName -Descending | ForEach-Object FullName)
    if ($globalPython -and $globalPython.Source -notlike '*\Microsoft\WindowsApps\*') { $pathsToTry += $globalPython.Source }
    foreach ($candidate in $pathsToTry) {
        try {
            $paths = & $candidate -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $paths) { return ($paths | Select-Object -Last 1) }
        } catch { }
    }
    return $null
}
$Python = Find-Python $PythonExe
if (!$Python) {
    if ($PythonExe -or $NoWinget -or !(Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        throw 'CPython 3.10+ with Tcl/Tk and pip is required. Install from https://www.python.org/downloads/windows/ and run again, or pass -PythonExe with its executable path.'
    }
    & winget.exe install --id Python.Python.3.12 --exact --source winget --scope user --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "winget failed (exit $LASTEXITCODE). Install CPython 3.12 with Tcl/Tk from python.org and rerun." }
    $Python = Find-Python
    if (!$Python) { throw 'Python was installed but could not be located with Tk enabled. Open a new PowerShell and rerun.' }
}
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
$App = Join-Path $InstallDir 'app'
if ($InstallDir -eq $Source -or $App -eq $Source) { throw 'Choose an install directory outside this checkout.' }
New-Item -ItemType Directory -Force -Path $InstallDir, $App | Out-Null
$Venv = Join-Path $InstallDir 'venv'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated Python environment.' }
}
& $VenvPython -m pip --disable-pip-version-check install -r $Requirement
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed (exit $LASTEXITCODE)." }
$copy = @'
from pathlib import Path
import shutil, sys
source, app = map(Path, sys.argv[1:])
if source.resolve() == app.resolve(): raise SystemExit("Install target resolves to the source.")
for name in ("diffraction", "simulation", "configs"):
    shutil.copytree(source/name, app/name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
'@
& $VenvPython -c $copy $Source $App
if ($LASTEXITCODE -ne 0) { throw 'Could not copy the GUI source files.' }
$Programs = [Environment]::GetFolderPath('Programs')
if (!$Programs) { throw 'Windows did not return a per-user Start menu folder.' }
$ShortcutPath = Join-Path $Programs 'Geometric Diffraction.lnk'
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = Join-Path $Venv 'Scripts\pythonw.exe'
$Shortcut.Arguments = '-m diffraction.gui'
$Shortcut.WorkingDirectory = $App
$Shortcut.Description = 'Geometric electron diffraction indexer'
$Shortcut.Save()
Write-Host 'Installed. Open Geometric Diffraction from the Start menu.'
Write-Host ('For troubleshooting run: cd "{0}"; & "{1}" -m diffraction.gui' -f $App, $VenvPython)
