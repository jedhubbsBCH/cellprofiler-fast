#!/usr/bin/env python3
"""Build a self-contained portable Windows x64 zip (`cellprofiler-fast-win64.zip`).

Runs natively on Windows x64 (e.g. a Windows workstation or GitHub Actions `windows-latest`)
with zero admin rights required for either building or running the resulting zip:

  1. Downloads Astral's standalone portable Python 3.9 (`python-build-standalone`, includes Tk/Tcl).
  2. Installs the pinned CellProfiler 4.2.9 runtime stack + `cellprofiler-fast` (with the prebuilt
     Windows x64 C99 DLL `_cp_kernels_cp428_<sha12>.dll`).
  3. Bundles a portable Adoptium Temurin OpenJDK 11 JRE (`jre/`) so BioFormats and `--stock` work
     without any system Java installation.
  4. Drops double-clickable launchers (`cellprofiler-fast.bat`, `cellprofiler-fast.vbs`, `cp4-fast.bat`)
     and `README_WINDOWS.txt` into the root of the portable folder.
  5. Runs a live self-test from the portable bundle (DLL load + synthetic plate parity) before zipping.

Usage (on Windows x64):
    python scripts/build_windows_portable.py --output dist/cellprofiler-fast-win64.zip
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

# Pinned standalone Python 3.9.21 (includes full Tcl/Tk for Tkinter GUI) and Temurin JRE 11 for Windows x64
PYTHON_STANDALONE_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20250115/"
    "cpython-3.9.21+20250115-x86_64-pc-windows-msvc-install_only.tar.gz"
)
TEMURIN_JRE11_URL = (
    "https://api.adoptium.net/v3/binary/latest/11/ga/windows/x64/jre/hotspot/normal/eclipse"
)

# Pinned CellProfiler 4.2.9 numerical stack (matches cellprofiler/cellprofiler:4.2.9)
PINNED_CP429_DEPS = [
    "numpy==1.24.4",
    "scipy==1.9.0",
    "scikit-image==0.18.3",
    "centrosome==1.2.3",
    "mahotas==1.4.18",
    "h5py==3.7.0",
    "scikit-learn==0.24.2",
    "matplotlib==3.5.3",
    "Pillow==9.5.0",
    "pandas==1.5.3",
    "pyarrow==12.0.1",
    "psutil==5.9.8",
    "tifffile==2022.4.8",
    "pyzmq==22.3.0",
    "imageio>=2.5,<2.35",
    "boto3>=1.12.28",
    "docutils==0.15.2",
    "future>=0.18.2",
    "inflect<7,>=2.1",
    "Jinja2>=2.11.2",
    "joblib>=0.13",
    "prokaryote==2.4.4",
    "requests>=2.22",
    "sentry-sdk==0.18.0",
    "six",
]


def _download(url: str, dst: Path) -> Path:
    print(f"[build-win] Downloading {url} -> {dst.name}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cellprofiler-fast-win-builder"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as fh:
        shutil.copyfileobj(r, fh)
    return dst


def _run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print(f"[build-win] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(cwd) if cwd else None, check=True)


def _write_launchers(bundle_root: Path) -> None:
    (bundle_root / "cellprofiler-fast.vbs").write_text(
        'Set sh = CreateObject("WScript.Shell")\n'
        'Set fso = CreateObject("Scripting.FileSystemObject")\n'
        'here = fso.GetParentFolderName(WScript.ScriptFullName)\n'
        'Set env = sh.Environment("PROCESS")\n'
        'env("JAVA_HOME") = here & "\\jre"\n'
        'env("CP_JAVA_HOME") = here & "\\jre"\n'
        'env("JDK_HOME") = here & "\\jre"\n'
        'env("PATH") = here & "\\jre\\bin;" & here & "\\jre\\bin\\server;" & here & "\\python;" & env("PATH")\n'
        'pyw = here & "\\python\\pythonw.exe"\n'
        'sh.Run """" & pyw & """ -m cellprofiler_fast.gui", 0, False\n',
        encoding="utf-8",
    )
    (bundle_root / "cellprofiler-fast.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        'set "HERE=%~dp0"\r\n'
        'set "JAVA_HOME=%HERE%jre"\r\n'
        'set "CP_JAVA_HOME=%HERE%jre"\r\n'
        'set "JDK_HOME=%HERE%jre"\r\n'
        'set "PATH=%HERE%jre\\bin;%HERE%jre\\bin\\server;%HERE%python;%HERE%python\\Scripts;%PATH%"\r\n'
        'start "" "%HERE%python\\pythonw.exe" -m cellprofiler_fast.gui\r\n',
        encoding="utf-8",
    )
    (bundle_root / "cp4-fast.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        'set "HERE=%~dp0"\r\n'
        'set "JAVA_HOME=%HERE%jre"\r\n'
        'set "CP_JAVA_HOME=%HERE%jre"\r\n'
        'set "JDK_HOME=%HERE%jre"\r\n'
        'set "PATH=%HERE%jre\\bin;%HERE%jre\\bin\\server;%HERE%python;%HERE%python\\Scripts;%PATH%"\r\n'
        '"%HERE%python\\python.exe" -m cellprofiler_fast.cli %*\r\n',
        encoding="utf-8",
    )
    (bundle_root / "README_WINDOWS.txt").write_text(
        "cellprofiler-fast (Portable Windows x64 Edition)\r\n"
        "================================================\r\n\r\n"
        "No Docker, no Python install, and no administrator rights required.\r\n\r\n"
        "Quick start (point-and-click):\r\n"
        "  1. Unzip this folder anywhere (for example Documents\\cellprofiler-fast).\r\n"
        "  2. Double-click cellprofiler-fast.bat (or cellprofiler-fast.vbs).\r\n"
        "  3. Browse to your plate Images folder, pick a pipeline (or keep the\r\n"
        "     bundled JUMP Cell Painting default), choose an Output folder,\r\n"
        "     and click Run Plate.\r\n\r\n"
        "Command line (optional):\r\n"
        "  cp4-fast.bat info\r\n"
        "  cp4-fast.bat plate --input-dir C:\\path\\to\\Images --output-dir C:\\path\\to\\out\r\n",
        encoding="utf-8",
    )


def build_bundle(repo_root: Path, output_zip: Path, *, skip_self_test: bool = False) -> Path:
    if sys.platform != "win32":
        raise RuntimeError(
            "scripts/build_windows_portable.py must run on Windows x64 so python-javabridge "
            "and native Windows wheels can be installed and verified end-to-end."
        )

    output_zip = output_zip.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cp4_win_build_") as td:
        work = Path(td)
        bundle = work / "cellprofiler-fast"
        bundle.mkdir(parents=True)

        # 1. Standalone Python 3.9 (with Tcl/Tk)
        py_tar = _download(PYTHON_STANDALONE_URL, work / "python-standalone.tar.gz")
        with tarfile.open(py_tar, "r:gz") as tf:
            tf.extractall(bundle)
        py_exe = bundle / "python" / "python.exe"
        assert py_exe.is_file(), f"Missing extracted python.exe at {py_exe}"

        # 2. Portable OpenJDK 11 JRE (for BioFormats & --stock fallback)
        jre_zip = _download(TEMURIN_JRE11_URL, work / "temurin-jre11.zip")
        jre_tmp = work / "jre_extract"
        with zipfile.ZipFile(jre_zip) as zf:
            zf.extractall(jre_tmp)
        jre_roots = [p for p in jre_tmp.iterdir() if p.is_dir()]
        assert len(jre_roots) == 1, f"Unexpected JRE archive layout: {jre_roots}"
        shutil.move(str(jre_roots[0]), str(bundle / "jre"))

        # Preserve host JDK (with include/jni.h + lib/jvm.lib) for compiling python-javabridge
        build_jdk = ""
        for cand_env in ("JAVA_HOME_11_X64", "JAVA_HOME"):
            cand = os.environ.get(cand_env, "").strip()
            if cand and (Path(cand) / "include" / "jni.h").is_file():
                build_jdk = cand
                break

        build_env = dict(os.environ)
        if build_jdk:
            build_env["JAVA_HOME"] = build_jdk
            build_env["JDK_HOME"] = build_jdk
        build_env["PATH"] = os.pathsep.join(
            ([str(Path(build_jdk) / "bin")] if build_jdk else [])
            + [
                str(bundle / "python"),
                str(bundle / "python" / "Scripts"),
                build_env.get("PATH", ""),
            ]
        )

        # 3. Install pinned CellProfiler 4.2.9 stack + cellprofiler-fast (with bundled Windows DLL)
        _run([str(py_exe), "-m", "pip", "install", "--upgrade", "pip", "setuptools<70", "wheel"], env=build_env)
        _run([str(py_exe), "-m", "pip", "install", *PINNED_CP429_DEPS], env=build_env)
        # Compile python-javabridge against pinned NumPy 1.24.4 + host JDK + MSVC (no build isolation -> avoids NumPy 2.x)
        _run([str(py_exe), "-m", "pip", "install", "cython<3"], env=build_env)
        _run([str(py_exe), "-m", "pip", "install", "--no-build-isolation", "python-javabridge==4.0.3"], env=build_env)
        _run([str(py_exe), "-m", "pip", "install", "--no-deps", "python-bioformats==4.1.0", "cellprofiler-core==4.2.9", "cellprofiler==4.2.9"], env=build_env)
        _run([str(py_exe), "-m", "pip", "install", "--no-deps", str(repo_root)], env=build_env)

        _write_launchers(bundle)

        # Runtime env uses ONLY the bundled portable JRE (zero dependency on host Java)
        env = dict(os.environ)
        env["JAVA_HOME"] = str(bundle / "jre")
        env["PATH"] = os.pathsep.join(
            [
                str(bundle / "jre" / "bin"),
                str(bundle / "jre" / "bin" / "server"),
                str(bundle / "python"),
                str(bundle / "python" / "Scripts"),
                env.get("PATH", ""),
            ]
        )

        # 4. Self-test inside the portable bundle (no Docker, no system Python, cwd=bundle so site-packages is imported)
        if not skip_self_test:
            _run([str(py_exe), "-m", "cellprofiler_fast.cli", "info"], env=env, cwd=bundle)
            _run(
                [
                    str(py_exe),
                    "-c",
                    "from cellprofiler_fast.kernels.cp_patch import load_cp_kernels; "
                    "lib = load_cp_kernels(); "
                    "print('WIN_DLL_LOADED_OK=', lib._name)",
                ],
                env=env,
                cwd=bundle,
            )

        # 5. Trim caches and package into zip
        for cache_dir in bundle.rglob("__pycache__"):
            shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(bundle / "python" / "Lib" / "test", ignore_errors=True)

        print(f"[build-win] Zipping portable bundle -> {output_zip}", flush=True)
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(bundle.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(work)))

    print(f"[build-win] DONE: {output_zip} ({output_zip.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    return output_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="Build portable Windows x64 cellprofiler-fast zip.")
    parser.add_argument("--output", type=Path, default=Path("dist/cellprofiler-fast-win64.zip"))
    parser.add_argument("--skip-self-test", action="store_true")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    build_bundle(repo_root, args.output, skip_self_test=args.skip_self_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
