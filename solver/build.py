"""One-command builder for the OpenCL GPU thermal-fluid LBM solver (pc_cfd_gpu).

No OpenCL SDK is required: solver/cl_min.h loads the driver's OpenCL library at run time.
"""
import os, shutil, subprocess, sys
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parent
BIN_DIR = SOLVER_DIR / "bin"
SRC = SOLVER_DIR / "pc_cfd_gpu.cpp"
OUT = BIN_DIR / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")


def main():
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    flags = ["-framework", "OpenCL"] if sys.platform == "darwin" else ([] if os.name == "nt" else ["-ldl"])
    base = ["-std=c++17", "-O3", str(SRC), *flags, "-o", str(OUT)]
    compilers = [[c, *base] for c in ("g++", "clang++") if shutil.which(c)]
    try:
        import ziglang  # noqa: F401
        tgt = ["-target", "x86_64-windows-gnu"] if os.name == "nt" else []
        compilers.append([sys.executable, "-m", "ziglang", "c++", "-w", *tgt, *base])
    except ImportError:
        pass
    if not compilers:
        sys.exit(
            "No C++ compiler found.\n"
            "Easiest zero-setup fix on Windows/Linux/macOS: `pip install ziglang` and re-run `python solver/build.py`."
        )

    for cmd in compilers:
        print("Building with:", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode == 0:
            # Remove any duplicate bin/lbm_kernel.cl so solver/lbm_kernel.cl is the single source of truth
            (BIN_DIR / "lbm_kernel.cl").unlink(missing_ok=True)
            print(f"Build succeeded -> {OUT}")
            return 0
    sys.exit("Build failed. See the compiler output above.")


if __name__ == "__main__":
    sys.exit(main())
