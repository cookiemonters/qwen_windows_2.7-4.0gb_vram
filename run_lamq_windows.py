import os
import sys
import threading

# Windows does not implement os.pread().
# Provide a thread-safe compatibility implementation.
if not hasattr(os, "pread"):
    _pread_lock = threading.Lock()

    def windows_pread(fd, size, offset):
        with _pread_lock:
            original_position = os.lseek(fd, 0, os.SEEK_CUR)
            try:
                os.lseek(fd, offset, os.SEEK_SET)
                return os.read(fd, size)
            finally:
                os.lseek(fd, original_position, os.SEEK_SET)

    os.pread = windows_pread

# Windows opens os.open() file descriptors in text mode unless O_BINARY is set,
# which corrupts binary weight reads (CRLF translation, early EOF on 0x1A).
if os.name == "nt" and hasattr(os, "O_BINARY"):
    _original_os_open = os.open

    def binary_os_open(path, flags, *args, **kwargs):
        return _original_os_open(path, flags | os.O_BINARY, *args, **kwargs)

    os.open = binary_os_open

# triton-windows bundles TinyCC but looks for it under the main site-packages; with a
# Microsoft Store Python it is installed in the user site-packages instead, so point CC at it.
if os.name == "nt" and "CC" not in os.environ:
    import importlib.util

    _triton_spec = importlib.util.find_spec("triton")
    if _triton_spec is not None and _triton_spec.origin:
        _tcc = os.path.join(os.path.dirname(_triton_spec.origin), "runtime", "tcc", "tcc.exe")
        if os.path.exists(_tcc):
            os.environ["CC"] = _tcc

# The fast CUDA kernels are compiled with MSVC (cl.exe). If this was not started from a
# Visual Studio developer prompt, load the Build Tools environment automatically.
if os.name == "nt":
    import shutil
    import subprocess

    if shutil.which("cl") is None:
        _vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                                "Microsoft Visual Studio", "Installer", "vswhere.exe")
        if os.path.exists(_vswhere):
            _vs = subprocess.run([_vswhere, "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath"],
                                 capture_output=True, text=True).stdout.strip()
            _vcvars = os.path.join(_vs, "VC", "Auxiliary", "Build", "vcvars64.bat") if _vs else ""
            if _vcvars and os.path.exists(_vcvars):
                _env = subprocess.run(f'call "{_vcvars}" >nul && set', shell=True,
                                      capture_output=True, text=True).stdout
                for _line in _env.splitlines():
                    _key, _sep, _value = _line.partition("=")
                    if _sep and _key:
                        os.environ[_key] = _value
                os.environ.setdefault("DISTUTILS_USE_SDK", "1")

# CUDA 13.x headers (CCCL) require MSVC's standard-conforming preprocessor. cl.exe reads
# extra flags from the CL environment variable, including when nvcc invokes it as host compiler.
if os.name == "nt" and "/Zc:preprocessor" not in os.environ.get("CL", ""):
    os.environ["CL"] = (os.environ.get("CL", "") + " /Zc:preprocessor").strip()

# Windows headers #define OUT (and IN) as empty macros, which breaks the runtime's CUDA FWHT
# kernel that uses OUT as a template parameter. Undefine it in that kernel's source before it
# is compiled; the change only affects this process, not the installed package.
if os.name == "nt":
    try:
        import runtime_cuda.inkling.rht as _rht

        _guard = "#include <cuda_runtime.h>"
        if _guard in _rht._CUDA_FWHT_SRC and "#undef OUT" not in _rht._CUDA_FWHT_SRC:
            _rht._CUDA_FWHT_SRC = _rht._CUDA_FWHT_SRC.replace(
                _guard, _guard + "\n#ifdef OUT\n#undef OUT\n#endif\n#ifdef IN\n#undef IN\n#endif", 1)
    except Exception as _exc:  # never block a run over this optional speed-up
        print(f"[run_lamq_windows] could not patch CUDA FWHT source: {_exc!r}", file=sys.stderr)

# tuning/rtx3080ti.json holds kernel settings measured on this card by runtime_cuda/tune.py. It is NOT
# enabled: end to end it was no faster than the runtime's borrowed RTX A4500 settings (41.3 vs 44.3
# tok/s; the tuner times a different model's shapes). To try it: set LAMQ_TUNING=<path to the file>.

# Split Qwen4 checkpoints: put all experts where the GPU can address them (VRAM + pinned RAM) and
# use the runtime's fused expert kernel + CUDA graphs instead of its per-expert loop.
# See lamq_split_fast.py; set LAMQ_SPLIT_FAST=0 to turn it off.
# Default peak GPU-memory budget for the whole process (GiB). 4 GiB measured: peak 3.8 GiB, ~24 tok/s
# answers, ~190 tok/s prompts, ~8.0 GB pinned RAM. 2.5 (the lowest): 2.7 GiB, ~17 tok/s, ~9.1 GB RAM.
# LAMQ_VRAM_GB=max: ~9.6 GiB, ~43 tok/s, ~2.1 GB RAM.
os.environ.setdefault("LAMQ_VRAM_GB", "4")
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lamq_split_fast

    lamq_split_fast.install()
except Exception as _exc:  # never block a run over this optional speed-up
    print(f"[run_lamq_windows] split-fast patch not installed: {_exc!r}", file=sys.stderr)

# Start the normal CUDA runtime CLI. Other scripts (e.g. chat_qwen.py) can `import run_lamq_windows`
# to get all the fixes above without starting the CLI.
if __name__ == "__main__":
    from runtime_cuda.cli import main

    raise SystemExit(main(sys.argv[1:]))
