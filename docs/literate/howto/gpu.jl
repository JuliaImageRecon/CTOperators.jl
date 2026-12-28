# # Run on a GPU
#
# The projectors are written once with
# [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) and run on the CPU
# (multi-threaded) and on GPUs from the same code. Where a projector runs is decided when it is
# created, by the array type in which it stores its geometry.
#
# ## Create the projector on the device
#
# Load the GPU package and pass its array type as `storage`. The geometry is created on the CPU as
# usual and copied to the device by the constructor, in the element type `eltype` (default
# `Float32`):
#
# ```julia
# using CTOperators, CUDA
# image = GridGeometry((256, 256, 256); center=(0, 0, 0))
# geometry = circular_cone_beam(; angles=range(0, 2pi, 721)[1:720], dso=500, dsd=1000,
#                               nu=512, nv=512, du=0.8)
# op = JosephProjector(image, geometry; storage=CuArray)
# ```
#
# For AMD GPUs use `ROCArray` (AMDGPU.jl), for Apple GPUs `MtlArray` (Metal.jl); Metal has no
# `Float64`. The test suite runs on CPUs and on NVIDIA and AMD GPUs.
#
# ## Choose the GPU
#
# On a machine with several GPUs, select one with `device!` of KernelAbstractions.jl (counted from 1)
# *before* creating the projector: the projector stores its geometry on the GPU that is active when
# it is created, and all data passed to it must live there.
#
# ```julia
# using KernelAbstractions: device!, ndevices
# ndevices(CUDABackend())              # number of GPUs
# device!(CUDABackend(), 2)            # the second GPU, for this task
# op = JosephProjector(image, geometry; storage=CuArray)
# ```

# ## Apply it to data on the device
#
# Image and projection data must live on the same device as the projector:
#
# ```julia
# x = CuArray(rand(Float32, 256, 256, 256))
# y = op * x                 # a CuArray of size (512, 512, 720)
# z = adjoint(op) * y        # back projection, a CuArray
# z_cpu = Array(z)           # back to the CPU
# ```
#
# Data on another device than the projector's raises an error from the GPU package (for example
# when a kernel is given a CPU array).
#
# `mul!(y, op, x)` and `mul!(z, adjoint(op), y)` reuse preallocated arrays. Iterative solvers work
# unchanged when their data lives on the device; the solvers of RegularizedLeastSquares.jl allocate
# their work arrays like the measured data. The normal operator `normalOperator(op)` of
# LinearOperatorCollection.jl runs on the projector's device. It holds one array of the size of the
# projection data, for the result of the forward projection:
#
# ```julia
# using RegularizedLeastSquares, LinearOperatorCollection
# solver = createLinearSolver(CGNR, op; AHA=normalOperator(op), iterations=20)
# x = solve!(solver, vec(y))      # y a CuArray: the iterations run on the GPU
# ```
#
# ## Move an existing projector
#
# `adapt` from [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) creates the same projector with its
# geometry on another device or in another precision:
#
# ```julia
# using Adapt
# op_gpu = adapt(CuArray, op_cpu)
# op_f64 = adapt(Array{Float64}, op_cpu)
# ```
#
# ## Precision
#
# `Float32` is the default; `Float64` (`eltype=Float64`) on the CPU or on GPUs with fast double
# precision gives reference results. The element type of a projector is that of its ray geometry and
# of its arithmetic.
#
# Images and data can also be stored in a lower precision, such as `Float16` or `BFloat16`, which
# halves their memory; the projector converts the values when it reads them and sums in its own
# element type. [Choose the Precision](@ref) shows the combinations and what each costs.
#
# ## Performance notes
#
# - The ray-driven projectors (Siddon, Joseph, distance-driven) run one thread per ray: their
#   forward projections need no atomic operations, their back projections add into the image from
#   many rays at once with atomic additions. For many cone-beam scans, the back projections of
#   Siddon's and Joseph's method run one thread per 16 voxels above each other (along `z`) instead,
#   without atomic additions (see [Back Projection by Voxels](@ref)). The voxel-driven projector is
#   the reverse of the ray-driven ones: one thread per voxel or run of voxels, atomic additions in
#   the forward projection, none in the back projection.
# - The workgroup size and the layout of the work over the threads (the order in which threads take
#   the rays, or the voxels per thread of the voxel-driven projector) can be tuned for a device with
#   the keyword `launch`, a [`LaunchConfig`](@ref); the defaults (tiles of 64 rays, one
#   tile per workgroup; runs of 2 voxels) were chosen on an AMD Radeon RX 7900 XT. See
#   [Workgroups, Ray Order and Runs of Voxels](@ref).
# - The memory of a projector is the geometry (a few numbers per view for detector geometries, two
#   points per ray for ray lists) and the masks. On GPUs,
#   the ray-driven projectors of many scans also hold a buffer, of 35 MB for 256³ and 138 MB for 512³ voxels
#   in `Float32`; such a projector must not be applied by several tasks at once. See
#   [The buffer](@ref launch-buffer) for its size and how to make it smaller.
# - [Tune a Projector for Your Device](@ref) lets the projector measure which settings are fastest on your GPU.
# - Creating a projector takes little time; for ordered subsets, create the projectors of all subsets once
#   (see [Use Ordered Subsets and Normalizations](@ref)).
