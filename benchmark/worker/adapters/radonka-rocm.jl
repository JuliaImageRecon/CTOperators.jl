# RadonKA.jl on an AMD GPU (AMDGPU.jl), Float32: as the CPU adapter radonka.jl, with image, data and angles as
# ROCArrays.
using AMDGPU
include("radonka-common.jl")

AMDGPU.device!(AMDGPU.devices()[DEVICE])         # before any array is created on it

device_name() = AMDGPU.HIP.name(AMDGPU.device())
device_array(::RKState, a) = ROCArray(a)
synchronize(::RKState) = AMDGPU.synchronize()
device_angles(a) = ROCArray(a)
