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
# [`SiddonProjector`](@ref) and the [`JosephProjector`](@ref) have both, and on GPUs they take voxels
# where the geometry allows it, because that is faster. This page describes why, how it works and when
# it applies. It is not another projection method: the weights stay those of the forward projection,
# unlike with the [`VoxelDrivenProjector`](@ref).

using CTOperators
include(joinpath(pkgdir(CTOperators), "docs", "utils", "columns_figures.jl")) #hide
nothing #hide

# ## Who writes to a voxel
#
# As pseudocode, the two ways are
#
# ```
# by rays                                          by voxels
#
# for each ray, in parallel                        for each voxel, in parallel
#   for each voxel on the ray                        sum = 0
#     atomic x[voxel] += weight * y[ray]             for each ray that passes the voxel
#                                                      sum += weight * y[ray]
#                                                    x[voxel] += sum
# ```
#
# The figure shows two threads that run at the same time, for one slice of an image and one view, with
# the weights of Joseph's method. On the right each thread also takes the voxels above and below its
# own, as the next section explains.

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
# shared. All rays of a detector column lie in one plane parallel to `z`. Seen from above, as in the
# figure, they are the same line; they differ only in their height. So the detector columns that
# pass a voxel, and the path of their rays through it as seen from above, are the same for all voxels
# above each other. They are calculated once for a stack of 16 voxels, which one thread handles:
#
# 1. For each view, project the stack onto the detector and take the detector columns around it.
# 2. For each of these columns, calculate where its rays pass through the stack, seen from above.
# 3. For each voxel of the stack, add up the detector rows whose rays pass it. The rays of a column have
#    evenly spaced heights there, so the thread can calculate which rows these are.
#
# The two methods differ in the second and third step. The next figure shows them from the side, for
# four voxels of a stack and the rays of one detector column. All four belong to the same thread; the
# colors only tell neighboring voxels apart.

fig = stack_figure() #hide
save("columns_stack.png", fig) #hide
nothing #hide
# ![The rays of a detector column in four voxels above each other, for Siddon's and Joseph's method](columns_stack.png)

# In [Siddon's Method](@ref) (left) a voxel gets the length of the ray inside it. Most rays stay in one
# voxel on their way through the stack, and this voxel gets the whole value. A ray that crosses the
# face between two voxels is split there: the color of each part shows the voxel that gets it.
#
# In [Joseph's Method](@ref) (right) only the height of the ray in the center plane of the voxels
# counts (dashed line). The ray is split between the two voxels whose centers (short lines) are above
# and below it, and the closer one gets more: the circles show the two shares.
#
# Gray parts belong to the voxels above and below the stack. If another thread has these voxels, it
# reads the same data values and adds up its own parts.
#
# The weights are the same as in the forward projection, so the back projection is still its exact
# adjoint up to rounding. Going by voxels only changes how the work is distributed. The
# [Voxel-Driven Method](@ref) also projects the voxels onto the detector, but it is a method of its own
# with other weights: it interpolates the data at the projected voxel center.
#
# ## Level rays
#
# In a parallel beam perpendicular to the `z` axis, and in the fan beam of a 2D image, a ray has the same height along
# its whole path. Its weight is then a product of two numbers: one that depends on the height, for the slice, and one
# from the path seen from above, for the voxel in the slice. The projector uses this to separate the two:
#
# 1. For each view and detector column, combine the detector rows to the slices of the image.
# 2. For each stack of 16 voxels, find the detector columns that pass it. All its voxels have the same weight from
#    above, so the thread calculates it once and multiplies it by 16 neighboring values.
#
# The second step no longer searches for the rows of a voxel, which makes it three to four times faster than for a cone
# beam. It is also the default on GPUs for images of a single slice.
#
# The idea to back project cone beams column by column over the voxels is from
# [RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl); the implementation here is our own.
#
# ## When it applies
#
# The projector checks its geometry when it is created. The back projection by voxels
# needs a [`ConeBeam`](@ref) or [`ArcConeBeam`](@ref), on any trajectory (circular, helical, …), or a
# [`ParallelBeam`](@ref), and in every view detector columns along `z` and rows perpendicular to `z`. The rays of a
# parallel beam must be perpendicular to `z`, too. A cone beam needs
#
# - the image, or the bounding box of its mask, between the source and the detector and more than two
#   voxels away from the source;
# - rays that cross more voxels along `x` or `y` than along `z`.
#
# With several rays per cell (see [Use Several Rays per Cell](@ref)) it works when the points are the
# same in every cell, as for `RegularPoints` and `Points`: the first rays of all cells then form
# columns, as do the second rays, and so on. The projector back projects these sets of rays one after
# the other into the same image and reuses the buffer described in the next section, so more rays per cell need no
# more memory. Jittered, random and Gaussian points differ from cell to cell, so the rays of a
# detector column have different paths.
#
# All other cases are back projected by rays: tilted detectors, points that differ
# from cell to cell, a curved detector sampled with one projector per sample (see
# [Sampling the Detector Cells](@ref)) and a [`RayList`](@ref). By default, so are images of a single
# slice whose rays are not level, where there is no stack to share the work, and everything on the
# CPU, where atomic operations cost less; there, the faster way depends on the problem. The other
# projectors have only one way: the distance-driven method goes by rays, the voxel-driven method by
# voxels.
#
# ## Weighting the data once
#
# Both methods calculate which fraction of a ray, from the source to the detector cell, belongs to a
# voxel, and multiply it by the length of the whole ray. This length is the same for all voxels of the
# ray and takes a square root to calculate. A ray passes several hundred voxels in an image of 256³, and
# by voxels each of them would calculate the length again. So the projector multiplies the data by the
# lengths of the rays first, once per value, and stores the result in a buffer. Masked rays become zero
# in the same step, and with several rays per cell the weight of the ray is multiplied as well. The
# threads of the voxels then only read the buffer.
#
# The buffer does not hold the whole scan. The views are taken in batches, by default of 16 (which
# has nothing to do with the 16 voxels per thread, a fixed number): the projector fills
# the buffer with the weighted data of one batch, back projects it, and continues with the next. So
# its size depends on the detector, not on the number of views. A batch of 256 × 256 cells takes 4 MB
# in `Float32`, one of 2048 × 2048 cells 268 MB. For level rays it holds the slices of the image instead of the
# detector rows, and for an image of a single slice 64 views, which take 0.5 MB for 2048 cells.
# Small tables of the rays are added to this, but no copy of the image.
#
# The buffer is allocated with the projector and reused by every back projection. The [Forward
# Projection by Blocks](@ref) uses the same one. [How a Projection Runs](@ref) describes its size and who shares it.
#
# ## Configuration
#
# The keyword `launch` takes a [`LaunchConfig`](@ref) with two options for this: `buffersize`, the
# size of the buffer in bytes, and `backprojection`, which is `:auto` (the default described above),
# `:rays` or `:voxels`. Keep `:auto` unless a measurement of your problem says otherwise. `:voxels`
# also works on the CPU and for 2D images; for a geometry that does not meet the conditions above it
# gives an `ArgumentError`. The choice changes the result only by rounding, as this example on the CPU
# shows:

image = GridGeometry((32, 32, 32); center=(0, 0, 0))
geometry = circular_cone_beam(; angles=range(0, 2pi, 61)[1:60], dso=64, dsd=128, nu=32, nv=32, du=2, dv=2)
by_rays = JosephProjector(image, geometry; launch=LaunchConfig(; backprojection=:rays))
by_voxels = JosephProjector(image, geometry; launch=LaunchConfig(; backprojection=:voxels))
y = by_rays * ones(Float32, 32, 32, 32)
x_rays, x_voxels = adjoint(by_rays) * y, adjoint(by_voxels) * y
maximum(abs, x_rays - x_voxels) / maximum(x_rays)

# On an AMD Radeon RX 7900 XT, the back projection of a circular cone beam into 256³ voxels takes a
# third of the time by voxels with Siddon's method, and about a ninth with Joseph's. For a parallel beam it is
# a tenth and a 28th. More
# measurements are in our
# [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md).
