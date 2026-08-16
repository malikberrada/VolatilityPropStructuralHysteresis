from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
import pybind11

ROOT = pathlib.Path(__file__).parent.resolve()
SRC = ROOT / "src" / "vpsh"
# setuptools requires Extension.sources to be relative to setup.py.
# Keep native compiler subprocess paths absolute, but package metadata paths relative.
NATIVE_CPP = "src/vpsh/_native.cpp"


def _cuda_home() -> pathlib.Path | None:
    for key in ("CUDA_HOME", "CUDA_PATH"):
        v = os.environ.get(key)
        if v and pathlib.Path(v).exists():
            return pathlib.Path(v)
    nvcc = shutil.which("nvcc")
    if nvcc:
        p = pathlib.Path(nvcc).resolve()
        return p.parent.parent
    return None


def _detect_archs() -> list[str]:
    env = os.environ.get("VPSH_CUDA_ARCHS")
    if env:
        return sorted({x.replace(".", "").strip() for x in env.split(",") if x.strip()})
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        vals = sorted({x.strip().replace(".", "") for x in out.splitlines() if x.strip()})
        if vals:
            return vals
    except Exception:
        pass
    # Safe build fallback for Ampere-class research workstations; override with VPSH_CUDA_ARCHS.
    return ["86"]


class BuildExtCUDA(build_ext):
    def build_extensions(self):
        cuda_home = _cuda_home()
        cuda_mode = os.environ.get("VPSH_NATIVE_CUDA", "auto").strip().lower()
        force_cpu = cuda_mode in {"0", "false", "no", "off"}
        require_cuda = cuda_mode in {"1", "true", "yes", "on", "required"}
        nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
        nvcc_exists = bool(cuda_home and (cuda_home / "bin" / nvcc_name).exists())
        use_cuda = bool(nvcc_exists and not force_cpu)

        if require_cuda and not use_cuda:
            raise RuntimeError(
                "VPSH_NATIVE_CUDA=1 but nvcc was not found. "
                "Set CUDA_PATH/CUDA_HOME to a valid CUDA Toolkit, or use VPSH_NATIVE_CUDA=0 for CPU-only."
            )

        ext = self.extensions[0]
        if use_cuda:
            self._compile_cuda(ext, cuda_home)
            ext.define_macros.append(("VPSH_WITH_CUDA", "1"))
            ext.include_dirs.append(str(cuda_home / "include"))
            if os.name == "nt":
                ext.library_dirs.append(str(cuda_home / "lib" / "x64"))
            else:
                ext.library_dirs.append(str(cuda_home / "lib64"))
                ext.runtime_library_dirs = [str(cuda_home / "lib64")]
            ext.libraries.extend(["cudart", "cublas", "cusolver"])
        else:
            print("[vpsh] CUDA compiler not found or VPSH_NATIVE_CUDA=0: building CPU extension only.")

        if self.compiler.compiler_type == "msvc":
            ext.extra_compile_args = ["/O2", "/std:c++17", "/EHsc", "/openmp"]
        else:
            ext.extra_compile_args = ["-O3", "-std=c++17", "-fopenmp", "-ffast-math"]
            ext.extra_link_args = ["-fopenmp"]

        super().build_extensions()

    def _compile_cuda(self, ext: Extension, cuda_home: pathlib.Path):
        build_temp = pathlib.Path(self.build_temp)
        build_temp.mkdir(parents=True, exist_ok=True)
        nvcc = cuda_home / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        obj = build_temp / ("vpsh_kernels.obj" if os.name == "nt" else "vpsh_kernels.o")
        src = SRC / "kernels.cu"
        archs = _detect_archs()

        cmd = [str(nvcc), "-c", str(src), "-o", str(obj), "-O3", "--use_fast_math", "-std=c++17"]

        # New MSVC toolsets can be newer than the host-compiler whitelist in older CUDA Toolkits
        # (for example CUDA 12.0). NVIDIA exposes this override explicitly; keep it opt-in.
        allow_unsupported = os.environ.get("VPSH_ALLOW_UNSUPPORTED_COMPILER", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        if os.name == "nt" and allow_unsupported:
            cmd += ["-allow-unsupported-compiler"]

        host_compiler = os.environ.get("VPSH_CUDA_HOST_COMPILER", "").strip()
        if host_compiler:
            cmd += ["-ccbin", host_compiler]
        for a in archs:
            cmd += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        # PTX for the highest detected architecture gives some forward compatibility.
        cmd += ["-gencode", f"arch=compute_{archs[-1]},code=compute_{archs[-1]}"]
        if os.name == "nt":
            cmd += ["-Xcompiler", "/O2,/MD"]
        else:
            cmd += ["-Xcompiler", "-O3,-fPIC"]
        print("[vpsh] NVCC:", " ".join(cmd))
        subprocess.check_call(cmd)
        ext.extra_objects = list(getattr(ext, "extra_objects", []) or []) + [str(obj)]


ext_modules = [
    Extension(
        "vpsh._native",
        [NATIVE_CPP],
        include_dirs=[pybind11.get_include()],
        define_macros=[],
        libraries=[],
        library_dirs=[],
        language="c++",
    )
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExtCUDA})
