from setuptools import setup
import os
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, SyclExtension

ROOT = os.path.dirname(os.path.abspath(__file__))

# LIETORCH_NO_EXT=1 skips the CUDA/CPU extensions (only lietorch_sycl is then usable for SE3 on XPU)
NO_EXT = os.environ.get("LIETORCH_NO_EXT", "0") == "1"
ext_modules = [] if NO_EXT else [
        CUDAExtension("lietorch_backends", 
            include_dirs=[
                os.path.join(ROOT, "lietorch/include"), 
                os.path.join(ROOT, "eigen")],
            sources=[
                "lietorch/src/lietorch.cpp", 
                "lietorch/src/lietorch_gpu.cu",
                "lietorch/src/lietorch_cpu.cpp"],
            extra_compile_args={
                "cxx": ["-O2"], 
                "nvcc": ["-O2"],
            }),

        CUDAExtension("lietorch_extras", 
            sources=[
                "lietorch/extras/altcorr_kernel.cu",
                "lietorch/extras/corr_index_kernel.cu",
                "lietorch/extras/se3_builder.cu",
                "lietorch/extras/se3_inplace_builder.cu",
                "lietorch/extras/se3_solver.cu",
                "lietorch/extras/extras.cpp",
            ],
            extra_compile_args={
                "cxx": ["-O2"], 
                "nvcc": ["-O2"],
            }),
]

# LIETORCH_SYCL=1 builds the XPU ops (lietorch_sycl) from the lietorch_xpu_*.sycl files
if os.environ.get("LIETORCH_SYCL", "0") == "1":
    ext_modules.append(
        SyclExtension("lietorch_sycl",
            include_dirs=[os.path.join(ROOT, "lietorch/include")],
            sources=[
                "lietorch/src/lietorch_xpu_unary.sycl",
                "lietorch/src/lietorch_xpu_binary.sycl",
                "lietorch/src/lietorch_xpu_actions.sycl",
                "lietorch/src/lietorch_xpu_misc.sycl",
                "lietorch/src/lietorch_xpu_bindings.sycl",
            ]))

setup(
    name="lietorch",
    version="0.3",
    description="Lie Groups for PyTorch",
    author="Zachary Teed",
    packages=["lietorch"],
    ext_modules=ext_modules,
    cmdclass={ "build_ext": BuildExtension }
)
