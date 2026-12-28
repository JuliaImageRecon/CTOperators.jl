# # Tune a Projector for Your Device
#
# How fast a projection runs depends on how the work is laid out: whether the rays go through the image in blocks, how
# large the buffer for them is, whether the back projection goes by rays or by voxels. The projectors choose with
# fixed rules, which were measured on one GPU (see [Workgroups, Ray Order and Runs of Voxels](@ref)). None of
# this changes the result, except for rounding.
#
# Tuning is worth it for many projections of the same kind: an iterative reconstruction, or many scans with the same
# geometry, above all on another GPU than ours. For a few projections, the measurement takes longer than it saves.
#
# ## Let the projector measure
#
# With `launch=:tune`, the constructor times the alternatives for your image and geometry on your device and
# takes the fastest. It works for all projectors; here with Joseph's method on the CPU:

using CTOperators

image = GridGeometry((32, 32, 32); center=(0, 0, 0))
geometry = circular_cone_beam(; angles=range(0, 2pi, 41)[1:40], dso=64, dsd=128, nu=32, nv=32, du=2, dv=2)
op = JosephProjector(image, geometry; launch=:tune)
op isa JosephProjector

# The projector holds what was found, a [`LaunchConfig`](@ref), in `op.launch`. Projectors made from it with
# [`subset`](@ref) or `adapt` keep it and do not measure again.
#
# ## Keep the result, or limit the memory
#
# [`CTOperators.tune`](@ref) returns only the configuration. You can print it, write it into your script, and
# use it for other scans of about the same size on the same device. With `maxbuffer`, it considers only buffers up to
# this size in bytes, here 1 MiB:

launch = CTOperators.tune(JosephProjector, image, geometry; maxbuffer=2^20)
op = JosephProjector(image, geometry; launch)
op.launch === launch

# On a GPU, pass the same `storage` to both:
#
# ```julia
# using CUDA
# launch = CTOperators.tune(JosephProjector, image, geometry; storage=CuArray, maxbuffer=64 * 2^20)
# op = JosephProjector(image, geometry; storage=CuArray, launch)
# ```
#
# ## What to expect
#
# - Every alternative projects the whole problem a few times, and Julia compiles each one first. Creating the projector
#   takes accordingly longer, and an image and a set of data have to fit into the memory of the device.
# - Times vary, and other programs on the device disturb them. If two alternatives are about equally fast, the result can
#   differ from run to run. An alternative with a buffer, or a larger one, is only taken if it is at least 5 % faster.
# - A configuration belongs to a device and a size of the problem. Measure again for another GPU or a much
#   larger image.
#
# ## Set the options yourself
#
# To save memory without a measurement, set `buffersize` of [`LaunchConfig`](@ref); [The buffer](@ref
# launch-buffer) says how much is useful. The number of threads per workgroup and, for the ray-driven projectors, the
# order of the rays are not measured by `tune`; the script `benchmark/tune_launch.jl` of the repository compares them.
