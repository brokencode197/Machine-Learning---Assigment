import os
import shutil
import sys
from pathlib import Path

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _find_conda_compiler() -> tuple[str | None, str | None]:
    """Return (gcc, gxx) paths from active Python prefix if system g++ is unavailable."""
    if sys.platform == "win32" or os.environ.get("CXX") or shutil.which("g++") is not None:
        return None, None
    candidates = [
        Path(sys.prefix),
        Path(sys.executable).resolve().parent.parent,
    ]
    if os.environ.get("CONDA_PREFIX"):
        candidates.append(Path(os.environ["CONDA_PREFIX"]))
    for prefix in candidates:
        conda_gxx = prefix / "bin" / "x86_64-conda-linux-gnu-g++"
        conda_gcc = prefix / "bin" / "x86_64-conda-linux-gnu-gcc"
        if conda_gxx.exists():
            return (
                str(conda_gcc) if conda_gcc.exists() else None,
                str(conda_gxx),
            )
    return None, None


_CONDA_GCC, _CONDA_GXX = _find_conda_compiler()
if _CONDA_GCC:
    os.environ["CC"] = _CONDA_GCC
if _CONDA_GXX:
    os.environ["CXX"] = _CONDA_GXX


class BuildExt(build_ext):
    def build_extensions(self):
        if _CONDA_GXX:
            # Override sysconfig's cached 'g++' executable inside setuptools UnixCCompiler
            cc = _CONDA_GCC or _CONDA_GXX
            self.compiler.set_executable("compiler", f"{cc} -pthread")
            self.compiler.set_executable("compiler_so", f"{_CONDA_GXX} -pthread -fPIC")
            self.compiler.set_executable("compiler_cxx", f"{_CONDA_GXX} -pthread -fPIC")
            self.compiler.set_executable("compiler_so_cxx", f"{_CONDA_GXX} -pthread -fPIC")
            self.compiler.set_executable("linker_so", f"{_CONDA_GXX} -pthread -shared")
            self.compiler.set_executable("linker_so_cxx", f"{_CONDA_GXX} -pthread -shared")
        ct = self.compiler.compiler_type
        opts = []
        link_opts = []
        if ct == "msvc":
            opts = [
                "/O2",
                "/std:c++17",
                "/openmp",
                "/DNDEBUG",
                "/EHsc",
                "/permissive-",
                "/bigobj",
            ]
            link_opts = []
        elif ct in ("unix", "mingw32"):
            opts = [
                "-O3",
                "-std=c++17",
                "-march=native",
                "-fopenmp",
                "-DNDEBUG",
                "-Wall",
                "-Wextra",
                "-fvisibility=hidden",
            ]
            link_opts = ["-fopenmp"]
        for ext in self.extensions:
            ext.extra_compile_args = opts
            ext.extra_link_args = link_opts
        super().build_extensions()


ext_modules = [
    Extension(
        "mcts_cpp",
        sources=["cpp/mcts_engine.cpp"],
        include_dirs=[
            pybind11.get_include(),
            "cpp",
            "cpp/third_party",
        ],
        language="c++",
    ),
]

setup(
    name="mcts_cpp",
    version="0.1.0",
    description="KataGo-style C++17 Bitboard & Flat-Arena MCTS Engine",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExt},
    zip_safe=False,
)
