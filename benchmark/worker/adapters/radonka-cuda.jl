# RadonKA.jl on an NVIDIA GPU (CUDA.jl), Float32: as the CPU adapter radonka.jl, with image, data and angles as
# CuArrays.
using CUDA
include("radonka-common.jl")

CUDA.device!(DEVICE - 1)         # before any array is created on it (CUDA counts from 0)

device_name() = CUDA.name(CUDA.device())
device_array(::RKState, a) = CuArray(a)
synchronize(::RKState) = CUDA.synchronize()
device_angles(a) = CuArray(a)
