"""Builds the C++ decoder core; everything else is declared in pyproject.toml.

    pip install -e . --no-deps                      optimised for this machine (-march=native)
    NRSIM_PORTABLE=1 pip install -e . --no-deps     for any machine of this architecture

    NRSIM_NO_CPP=1 pip install -e . --no-deps       without the core: decoding then uses NumPy

Run it again after editing the .cpp file. If the core does not compile the install fails and shows the
compiler's message: a silent fallback to NumPy would only be noticed later, as a slow simulation.
"""

import os

from pybind11.setup_helpers import Pybind11Extension, build_ext, has_flag
from setuptools import setup


class BuildExt(build_ext):
    def build_extensions(self):
        if self.compiler.compiler_type != "msvc":
            # Bit-exactness against NumPy: no fused multiply-add (it rounds once instead of twice), and no
            # -ffast-math (it reorders sums). The two -fno flags only drop bookkeeping that blocks SIMD.
            flags = ["-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math"]
            if not os.environ.get("NRSIM_PORTABLE"):
                flags.append("-march=native")
            for ext in self.extensions:
                ext.extra_compile_args += [f for f in flags if has_flag(self.compiler, f)]
        super().build_extensions()


core = Pybind11Extension("nrsim.coding._ldpc_core", ["src/nrsim/coding/_ldpc_core.cpp"], cxx_std=17)

setup(
    ext_modules=[] if os.environ.get("NRSIM_NO_CPP") else [core],
    cmdclass={"build_ext": BuildExt},
)
