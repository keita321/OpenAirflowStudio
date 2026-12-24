"""Cross-platform 1-command builder for the OpenCL GPU Thermal-Fluid LBM Solver (pc_cfd_gpu)."""
import os, shutil, subprocess, sys
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parent
BIN_DIR = SOLVER_DIR / "bin"
BIN_DIR.mkdir(parents=True, exist_ok=True)
SRC = SOLVER_DIR / "pc_cfd_gpu.cpp"
CL = SOLVER_DIR / "lbm_kernel.cl"
OUT = BIN_DIR / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")


def find_opencl_flags():
    if sys.platform == "darwin":
        return ["-framework", "OpenCL"]
    if os.name == "nt":
        for root in (
            os.environ.get("CUDA_PATH", ""),
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
            str(SOLVER_DIR / "opencl"),
        ):
            if not root:
                continue
            inc = Path(root) / "include"
            lib = Path(root) / "lib" / "x64" / "OpenCL.lib"
            if not lib.exists():
                lib = Path(root) / "lib" / "OpenCL.lib"
            if inc.exists() and lib.exists():
                return [f"-I{inc}", str(lib)]
        return ["-lOpenCL"]
    return ["-lOpenCL"]


def main():
    flags = find_opencl_flags()
    compilers = []
    if shutil.which("g++"):
        compilers.append(["g++", "-std=c++17", "-O3", str(SRC), *flags, "-o", str(OUT)])
    if shutil.which("clang++"):
        compilers.append(["clang++", "-std=c++17", "-O3", str(SRC), *flags, "-o", str(OUT)])
    try:
        import ziglang  # noqa: F401
        tgt = ["-target", "x86_64-windows-gnu"] if os.name == "nt" else []
        compilers.append([sys.executable, "-m", "ziglang", "c++", "-std=c++17", "-O3", "-w", *tgt, str(SRC), *flags, "-o", str(OUT)])
    except ImportError:
        pass

    if not compilers:
        sys.exit("No C++ compiler found (install g++, clang++, or `pip install ziglang`).")

    for cmd in compilers:
        print("Building with:", " ".join(cmd), flush=True)
        pr = subprocess.run(cmd)
        if pr.returncode == 0:
            shutil.copy2(CL, BIN_DIR / "lbm_kernel.cl")
            print(f"Build succeeded -> {OUT}")
            return 0
    sys.exit("Build failed. Ensure OpenCL headers/libraries are available (e.g. ocl-icd-opencl-dev on Linux or CUDA Toolkit on Windows).")


if __name__ == "__main__":
    sys.exit(main())
