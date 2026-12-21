# -*- mode: python ; coding: utf-8 -*-
import importlib.util
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent

_stage_spec = importlib.util.spec_from_file_location(
    "stage_bundled_models",
    str(ROOT / "scripts" / "stage_bundled_models.py"),
)
if _stage_spec is None or _stage_spec.loader is None:
    raise RuntimeError("Could not load scripts/stage_bundled_models.py")
_stage_mod = importlib.util.module_from_spec(_stage_spec)
sys.modules[_stage_spec.name] = _stage_mod
_stage_spec.loader.exec_module(_stage_mod)
bundled_ocr_dir = _stage_mod.stage_bundled_rapidocr(ROOT / "tmp" / "bundled_models")

datas = (
    copy_metadata("homr")
    + copy_metadata("rapidocr")
    + copy_metadata("truststore")
    + copy_metadata("certifi")
    + collect_data_files("certifi")
    + [
        (str(ROOT / "src" / "pdf2musescore" / "assets"), "pdf2musescore/assets"),
        (str(bundled_ocr_dir), "bundled_models/rapidocr/3.10.0"),
        (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    ]
)
binaries = []
hiddenimports = (
    [
        "certifi",
        "truststore",
        "PIL.ImageTk",
        "PIL._tkinter_finder",
    ]
    + collect_submodules("pdf2musescore")
    + collect_submodules("musicxml_instruments")
)

for pkg in ("homr", "rapidocr", "pypdfium2", "pypdfium2_raw"):
    pkg_excludes = ["**/*.onnx", "**/*.pth", "**/*.zip"] if pkg in ("homr", "rapidocr") else []
    datas += collect_data_files(pkg, excludes=pkg_excludes)
    binaries += collect_dynamic_libs(pkg)
    hiddenimports += collect_submodules(pkg)

binaries += collect_dynamic_libs("onnxruntime")
hiddenimports += collect_submodules("onnxruntime")

# Bundle the latest VC++ 14.40+ redistributable DLLs from System32 so they override
# any older bundled Python msvcp140.dll (required by onnxruntime 1.23+ on Windows).
sys32 = Path(r"C:\Windows\System32")
vc_dll_names = {
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "concrt140.dll",
}

a = Analysis(
    [str(ROOT / "src" / "pdf2musescore" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "datasets",
        "editdistance",
        "hf_xet",
        "huggingface_hub",
        "matplotlib",
        "multiprocess",
        "music21",
        "mypy",
        "pandas",
        "pyarrow",
        "pytest",
        "ruff",
        "scipy",
        "torch",
        "torchvision",
        "xxhash",
    ],
    noarchive=False,
)

# Strip any downloaded homr/rapidocr model weights (.onnx / .pth / .zip) from datas so
# the installer stays lightweight and downloads/updates models into the user cache.
a.datas = [
    d for d in a.datas
    if not (
        d[0].replace("/", "\\").lower().startswith(("homr\\", "rapidocr\\"))
        and d[0].lower().endswith((".onnx", ".pth", ".zip"))
    )
]

# Strip unused OpenCV video/FFmpeg DLL (~30 MB) — we only process still images.
a.binaries = [
    b for b in a.binaries
    if "opencv_videoio_ffmpeg" not in b[0].lower()
    and b[0].lower() not in vc_dll_names
]

for dll_name in sorted(vc_dll_names):
    dll_path = sys32 / dll_name
    if dll_path.is_file():
        a.binaries.append((dll_name, str(dll_path), "BINARY"))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="pdf2musescore",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
    icon=str(ROOT / "src" / "pdf2musescore" / "assets" / "icon.ico"),
    version=str(ROOT / "packaging" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="pdf2musescore",
)
