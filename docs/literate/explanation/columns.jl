# # Back Projection by Voxels
#
# A back projection adds, for every ray ``i`` and every voxel ``j`` that the ray passes, the product
# of the weight ``a_{ij}`` and the data value ``y_i`` to the voxel,
#
# ```math
# x_j = \sum_i a_{ij} \, y_i .
# ```
#
# The sum can be distributed over parallel threads in two ways. By rays, every thread takes one
# ``i`` and adds to all voxels its ray passes. By voxels, every thread takes some ``j`` and collects
# from all rays that pass them. Both give the same result up to rounding. The
# [`JosephProjector`](@ref) has both, and on GPUs it takes voxels where the geometry allows it,
# because that is faster. This page describes why, how it works and when it applies.

using CTOperators
include(joinpath(pkgdir(CTOperators), "docs", "utils", "columns_figures.jl")) #hide
nothing #hide

# ## Who writes to a voxel
#
# The figure shows two threads that run at the same time, for one slice of an image and one view.

fig = threads_figure() #hide
save("columns_threads.png", fig) #hide
nothing #hide
# ![Two threads of the back projection by rays, and two threads of the back projection by voxels](columns_threads.png)

# By rays (left), the threads of neighboring rays write to the same voxels (black frames). An
# addition reads the old value, adds to it and writes the sum back. If two threads do this at the
# same time, one of the additions can get lost, so each of them must be an atomic operation, which
# is slow on GPUs.
#
# By voxels (right), only one thread writes to a voxel. Both threads may read the data of the same
# ray (two-colored line), but reading a value at the same time is no conflict. A thread adds up its
# contributions in private variables and writes to the image once per batch of views, without atomic
# operations.
#
# ## Finding the rays of a voxel
#
# A ray finds its voxels by walking through the image. A voxel needs to know which rays pass it. In
# a list of arbitrary rays it would have to search for them. For a detector it can calculate them:
# the voxel is projected onto the detector ([`CTOperators.project_point`](@ref)), and only the rays
# of the cells around that point can pass it.
#
# In cone-beam scans whose detector columns run along the rotation axis `z`, much of this work is
# shared. All rays of a detector column lie in one plane parallel to `z`. Seen along `z`, as in the
# figure, they are the same line; they differ only in their height. So whatever a thread calculates
# in this view holds for all voxels above each other, and one thread handles 16 of them:
#
# 1. For each view, project the voxel onto the detector and take the detector columns around it.
# 2. For each of these columns, calculate where its rays cross the layer of the voxels, and
#    [Joseph's](@ref "Joseph's Method") weight in the plane.
# 3. At this place, the rays of the column have evenly spaced heights. Take the detector rows
#    between each two neighboring voxel centers, and split their values between the two voxels.
#
# The weights are the same as in the forward projection, so the back projection is still its exact
# adjoint up to rounding. This is different from the [Voxel-Driven Method](@ref), which also
# projects the voxels onto the detector, but interpolates the data there.
#
# The idea to back project cone beams column by column over the voxels is from
# [RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl), which does this for its own weights, the
# exact lengths of the rays in the voxels, with running sums along the detector columns. The
# implementation here is our own.
#
# ## When it applies
#
# The projector checks its geometry when it is created. The back projection by voxels
# needs a [`ConeBeam`](@ref) or [`ArcConeBeam`](@ref), on any trajectory (circular, helical, …), and
# in every view
#
# - detector columns along `z` and rows perpendicular to `z`;
# - the image between the source and the detector;
# - rays that cross more voxels along `x` or `y` than along `z`.
#
# All other cases are back projected by rays: tilted detectors, parallel beams, several rays per
# cell (see [Use Several Rays per Cell](@ref)) and a [`RayList`](@ref). So is everything on the CPU,
# where atomic operations cost less, and the faster way depends on the problem. The other projectors
# have only one way: Siddon's and the distance-driven method go by rays, the voxel-driven method by
# voxels.
#
# ## Memory and configuration
#
# The back projection by voxels takes the views in batches. It holds a buffer with the data of one
# batch, times the lengths of the rays, and small tables of its rays, but no copy of the image. With
# the default of 16 views and a detector of 256 × 256 cells the buffer takes 4 MB in `Float32`, with
# 2048 × 2048 cells 268 MB. It is allocated with the projector and reused by every back projection.
# Two consequences:
#
# - A projector must not be applied by several tasks at the same time. Give every task its own.
# - Every projector has its own buffer, also each one made with [`subset`](@ref).
#
# The keyword `launch` takes a [`LaunchConfig`](@ref) with two options for this: `viewbatch`, the
# number of views per batch, and `backprojection`, which is `:auto` (the default described above),
# `:rays` or `:voxels`:

image = GridGeometry((32, 32, 32); center=(0, 0, 0))
geometry = circular_cone_beam(; angles=range(0, 2pi, 61)[1:60], dso=64, dsd=128, nu=32, nv=32, du=2, dv=2)
by_rays = JosephProjector(image, geometry; launch=LaunchConfig(; backprojection=:rays))
by_voxels = JosephProjector(image, geometry; launch=LaunchConfig(; backprojection=:voxels, viewbatch=8))
y = by_rays * ones(Float32, 32, 32, 32)
x_rays, x_voxels = adjoint(by_rays) * y, adjoint(by_voxels) * y
maximum(abs, x_rays - x_voxels) / maximum(x_rays)

# Measurements are in our
# [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md).
