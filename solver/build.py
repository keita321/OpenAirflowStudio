"""One-command builder for the OpenCL GPU thermal-fluid LBM solver (pc_cfd_gpu).

No OpenCL SDK is required: solver/cl_min.h loads the driver's OpenCL library at run time.
"""
import os, shutil, subprocess, sys
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parent
BIN_DIR = SOLVER_DIR / "bin"
SRC = SOLVER_DIR / "pc_cfd_gpu.cpp"
OUT = BIN_DIR / ("pc_cfd_gpu.exe" if os.name == "nt" else "pc_cfd_gpu")


def _msvc_vcvars():
    if os.name != "nt":
        return None
    vsw = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vsw.is_file():
        cp = subprocess.run(
            [str(vsw), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            capture_output=True, text=True,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            vc = Path(cp.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if vc.is_file():
                return vc
    return None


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
    vcvars = _msvc_vcvars()
    if vcvars is not None:
        cmd_str = f'call "{vcvars}" >nul && cl /nologo /std:c++17 /O2 /EHsc /DNDEBUG "{SRC}" /Fe:"{OUT}" /Fo:"{BIN_DIR}\\pc_cfd_gpu.obj"'
        compilers.append(cmd_str)
    if not compilers:
        sys.exit(
            "No C++ compiler found.\n"
            "Easiest zero-setup fix on Windows/Linux/macOS: `pip install ziglang` and re-run `python solver/build.py`."
        )

    for cmd in compilers:
        use_shell = isinstance(cmd, str)
        print("Building with:", cmd if use_shell else " ".join(cmd), flush=True)
        if subprocess.run(cmd, shell=use_shell).returncode == 0:
            # Remove any duplicate bin/lbm_kernel.cl and temporary obj/pdb files
            (BIN_DIR / "lbm_kernel.cl").unlink(missing_ok=True)
            (BIN_DIR / "pc_cfd_gpu.obj").unlink(missing_ok=True)
            (BIN_DIR / "pc_cfd_gpu.pdb").unlink(missing_ok=True)
            print(f"Build succeeded -> {OUT}")
            return 0
    sys.exit("Build failed. See the compiler output above.")


if __name__ == "__main__":
    sys.exit(main())
