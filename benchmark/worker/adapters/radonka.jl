# RadonKA.jl on the CPU (KernelAbstractions), Float32.
include("radonka-common.jl")

device_name() = "CPU"
device_array(::RKState, a) = a
synchronize(::RKState) = nothing
device_angles(a) = a
