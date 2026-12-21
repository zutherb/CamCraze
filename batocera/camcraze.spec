# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the self-contained CamCraze bundle (--onedir).
# Build via batocera/build_bundle.sh – do not run on the Pi's Batocera itself.
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

a = Analysis(
    [os.path.join(ROOT, "run_camcraze.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[],
    hiddenimports=[
        "pygame._sdl2",
        "pygame._sdl2.video",
        "pygame._sdl2.controller",
        "pygame._sdl2.audio",
        "numpy",
        "cv2",
        "camcraze.integrations.robot",  # loaded only when robot.enabled is set
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PIL", "IPython", "pytest", "setuptools", "pip"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="camcraze",
    debug=False,
    strip=False,  # stripping breaks the page alignment of numpy's bundled OpenBLAS (manylinux wheels)
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,  # stripping breaks the page alignment of numpy's bundled OpenBLAS (manylinux wheels)
    upx=False,
    name="camcraze",
)
