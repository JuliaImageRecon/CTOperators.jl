# # Workgroups, Ray Order and Runs of Voxels
#
# The ray-driven projectors ([`SiddonProjector`](@ref), [`JosephProjector`](@ref),
# [`DistanceDrivenProjector`](@ref)) run one thread (a work-item in the terms of
# KernelAbstractions.jl) per data element, which traces its ray; the [`VoxelDrivenProjector`](@ref)
# runs one thread per voxel or run of voxels (see [Runs of voxels](@ref launch-runs)).
# Threads are launched in workgroups, groups of threads that run together on the same part of the
# device (thread blocks in CUDA; see the [terminology of
# KernelAbstractions.jl](https://juliagpu.github.io/KernelAbstractions.jl/stable/quickstart/#Terminology)).
# How large the workgroups are, and how the work is laid out over the threads, changes the speed;
# the results stay the same up to rounding (see [Effect](@ref launch-effect)). These choices are not
# part of [Siddon's Method](@ref) or [Joseph's Method](@ref). This page describes what CTOperators.jl
# does by default and how to change it with a [`LaunchConfig`](@ref). It is about threads that take rays;
# on GPUs, [`SiddonProjector`](@ref) and [`JosephProjector`](@ref) can also back project with threads that
# take voxels, see [Back Projection by Voxels](@ref).

using CTOperators
include(joinpath(pkgdir(CTOperators), "docs", "utils", "launch_figures.jl")) #hide
nothing #hide

# ## Ray order
#
# Projection data of a detector geometry is stored with the detector cell `u` varying fastest,
# then `v`, then the view. The order in which the threads take the rays need not be the same:
#
# - In **data order**, thread `j` traces ray `j`, so a workgroup traces consecutive cells of a
#   detector row.
# - In **tile order**, a workgroup traces a tile `(tu, tv, tk)`: `tu × tv` neighboring detector cells
#   in `tk` consecutive views.
#
# The figure shows the rays of the first two workgroups, for a small scan with 4 views of 16 × 8
# cells (`u` to the right, `v` upwards) and workgroups of 16 threads. (The defaults on GPUs are
# workgroups of 64 threads, with tiles such as `(8, 1, 8)` and `(8, 8, 1)`.)

fig = launch_figure() #hide
save("launch_order.png", fig) #hide
nothing #hide
# ![The detector cells and views of the first two workgroups in three orders](launch_order.png)

# The order matters because rays that run at the same time, or shortly after each other, are faster if
# they read voxels that are close together in memory. The image is stored with `x` varying fastest and
# `z` slowest, so a `z` layer is contiguous, and voxels in different layers are far apart.
#
# The next figure shows the `z` layers that the rays of each workgroup cross, for the same scan (a
# circular cone beam about the `z` axis) and an image of 16³ voxels. Each bar is a workgroup.

fig = layers_figure() #hide
save("launch_layers.png", fig) #hide
nothing #hide
# ![The z layers crossed by each workgroup with tiles of one view and with tiles of one row](launch_layers.png)

# In such a scan the source and every detector row stay at the same height in all views, so the rays
# of a row cross the same layers in every view. Tiles of one row in several views use this: the rays
# of a workgroup read fewer layers than those of a tile of one view (the height of the bars). In
# addition, all views of a row are traced before the next row, so workgroups that follow each other
# read the same layers, while tiles of one view go through the whole image again in every view (the
# order of the bars). In a helical scan the layers of a row change from view to view, which reduces
# both effects.
#
# The angle between the views matters as well. Within a layer, the rays of neighboring views read
# nearly the same voxels if the views are 1° apart, and mostly different ones if they are 10° apart.
# So scans with few views take longer per view, and so do interleaved subsets of the views (see [Use
# Ordered Subsets and Normalizations](@ref)). This comes from the geometry, and another order of the
# rays makes up for only a small part of it.
#
# Tiles only apply to detector geometries. The rays of a [`RayList`](@ref) are always traced in data
# order, since neighboring entries of a list need not be neighboring rays.
#
# ## [Effect](@id launch-effect)
#
# For the ray-driven projectors the forward projection gives identical results for every workgroup size and
# layout. The back projection, and the forward projection [by blocks](@ref launch-blocks), give the same
# results up to rounding, because the additions happen in a different order.
#
# The speed depends on the device and the problem; measurements on an AMD Radeon RX 7900 XT are in
# our [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md).
#
# ## Configuration
#
# Without the keyword `launch` (or with `LaunchConfig()`), a projector uses the defaults of the
# device it is on:
#
# - ray-driven projectors on GPUs: tiles of 64 rays, one tile per workgroup. The projector chooses
#   their shape from the geometry when it is created:
#   - every detector row stays at one height during the scan (circular cone-beam and fan-beam scans,
#     and parallel beams perpendicular to the axis, all about the `z` axis): 8 cells of a row in 8
#     views, `(8, 1, 8)`;
#   - every detector column stays at one height (the same scans with the detector turned, so that `u`
#     runs along the axis): `(1, 8, 8)`;
#   - otherwise, e.g. for helical scans, tilted detectors or a rotation about another axis: 8 × 8
#     cells of one view, `(8, 8, 1)`.
#
#   Heights that differ by at most one voxel count as the same. With fewer than 8 views, a tile of
#   one row (column) has more cells instead, and a single view takes `(8, 8, 1)`. If neither rows nor
#   columns keep their height, tiles of a few cells in all three directions, `(4, 4, 4)`, can be
#   faster, e.g. for laminography;
# - ray-driven projectors on the CPU: data order, and the workgroup size KernelAbstractions.jl
#   chooses;
# - the voxel-driven projector: see [Runs of voxels](@ref launch-runs).
#
# A projector moved with `adapt` switches to the defaults of its new device. The tile size was
# chosen on the GPU of our benchmarks; on other GPUs it is a starting point.
#
# To choose the settings yourself, pass a [`LaunchConfig`](@ref) with the keyword `launch`. Projectors
# made from the projector with `subset` or `adapt` keep it. The settings apply to the forward and the
# back projection, on any device, with one exception: the `layout` has no effect on a [back projection
# by voxels](@ref "Back Projection by Voxels"), which has the option `backprojection`
# described there, and workgroups of 8 × 8 threads on GPUs:
#
# ```julia
# launch = LaunchConfig(; layout=(16, 8))
# op = JosephProjector(image, geometry; storage=CuArray, launch)
# ```
#
# The `layout` says how the work is laid out over the threads; for the ray-driven projectors it is
# the tile, `(tu, tv, tk)` for `tu × tv` cells in `tk` views or `(tu, tv)` for one view, and
# `layout=()` is data order. Tiles of several views of one row, `(tu, 1, tk)`, or of one column,
# `(1, tv, tk)`, take all views of a row (column) before the next one; other tiles go view by view. A
# field left at `nothing` is derived: the layout is the default described above, and the workgroup
# size is one tile per workgroup (`tu * tv * tk` threads, 128 in the example) if the device allows
# workgroups that large; otherwise, and in data order, it is the size KernelAbstractions.jl chooses.
# A workgroup size that is given is used as it is: with a smaller one several workgroups share a
# tile, and one larger than the device or the kernel allows gives an error when the projector runs
# (from KernelAbstractions.jl or the GPU package).
#
# The best settings depend on the device and the problem. To find them, time a few combinations on a
# problem of the size you need (`image`, `geometry` and an image `x` on the device as in
# [Run on a GPU](@ref)):
#
# ```julia
# using CUDA
# for workgroupsize in (nothing, 32, 64, 128, 256), layout in ((), (8, 8), (8, 1, 8), (16, 1, 4))
#   op = JosephProjector(image, geometry; storage=CuArray, launch=LaunchConfig(; workgroupsize, layout))
#   y = op * x                                       # compile
#   adjoint(op) * y
#   tf = CUDA.@elapsed op * x
#   tb = CUDA.@elapsed adjoint(op) * y
#   println((workgroupsize, layout), ": forward ", round(1000tf; digits=1), " ms, back ",
#           round(1000tb; digits=1), " ms")
# end
# ```
#
# If the back projection goes by voxels, as for most cone beams on GPUs, only `workgroupsize` changes
# its time; compare `backprojection=:rays` and `:voxels` there.
#
# ## [Forward projection by blocks](@id launch-blocks)
#
# Neighboring rays that run mainly along `y` read voxels next to each other along `x`, which are next to
# each other in memory. Rays that run mainly along `x` read voxels next to each other along `y`, which
# are a whole row apart. In a scan around the object, about half of the rays are of this kind, so another
# memory order of the image would only make the other half slow.
#
# On GPUs, the ray-driven projectors can therefore project large images in blocks:
#
# - For the rays along `x`, a block of 128 layers of the image along `x` is copied with `x` and `y`
#   swapped. These rays are traced through the block and add their sums to the data. Then the next block
#   follows.
# - The other rays go through the image itself in blocks of 128 layers along `y` (or `z`). Rays that run
#   shortly after each other then read the same part of the image, which is still in the cache of the GPU.
#
# Blocks end between two layers of voxels, so the weights do not change, and it works for every geometry.
# Every block is a launch of its own, which takes time as well. With the default, `forwardprojection=:auto`,
# blocks are used on GPUs where they were faster in our benchmarks: for images with at least 256 voxels along
# `x` or `y`, if the rays cross at least 24 slices, as in most cone beams and helical scans. Rays of parallel
# beams stay in one slice, which fits into the cache; there, only Joseph's method takes blocks, for slices of
# 512² voxels or more. `:rays` and `:blocks` choose one way for every image, also on the CPU.
#
# [RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl) uses a swapped copy of the whole image and also
# follows the rays in bands.
#
# ## [The buffer](@id launch-buffer)
#
# The copy of a block needs memory, and so does the [back projection by voxels](@ref "Back Projection by
# Voxels"), for the weighted data of some views. A projector never does both at once, so it holds one buffer
# for the two, allocated when it is created. A projector that does neither, such as every projector on the
# CPU by default, has none.
#
# By default the buffer has room for 128 layers of the image or 16 views of the data, whichever is larger.
# `op.buffer` is the buffer, and `sizeof(op.buffer)` its size. In `Float32`, for cone beams:
#
# | image | detector | buffer | decided by |
# |---|---|---|---|
# | 128³ (no blocks) | 128² | 1 MB | 16 views |
# | 256³ | 256² | 35 MB | 128 layers |
# | 512³ | 512² | 138 MB | 128 layers |
# | 512³ | 2048² | 268 MB | 16 views |
# | 1024³ | 1024² | 551 MB | 128 layers |
#
# The option `buffersize` of [`LaunchConfig`](@ref) sets another size, in bytes. A block then has as many
# layers, and a batch as many views, as fit into it, at least one:
#
# ```julia
# launch = LaunchConfig(; buffersize=64 * 2^20)       # 64 MiB
# op = JosephProjector(image, geometry; storage=CuArray, launch)
# ```
#
# - The number of views hardly changes the time of the back projection. For the forward projection, 128 layers
#   were at or near the best in our benchmarks, also for large images. So the main reason to set `buffersize` is
#   to save memory.
# - Leave room for at least 64 layers, `(64 + 3) * (ny + 3) * nz * sizeof(T)` bytes for an image of
#   `nx × ny × nz` voxels and the element type `T`: this took up to 20 % longer than 128 layers. With much fewer,
#   blocks can take longer than whole rays; choose `forwardprojection=:rays` then.
# - Projectors made with [`subset`](@ref) or [`subset_blocks`](@ref) share the buffer of the projector they come
#   from, so many subsets need no more memory than one projector.
# - A projector with a buffer must not be applied by several tasks at the same time, and neither must projectors
#   that share one. `adapt` gives a copy with its own buffer.
#
# The rules and sizes were measured on one GPU, an AMD Radeon RX 7900 XT (see `benchmark/README.md` of the
# repository). On other devices they are a starting point; [Tune a Projector for Your Device](@ref) shows how to measure
# what is fastest on yours.
#
# ## [Runs of voxels](@id launch-runs)
#
# The [`VoxelDrivenProjector`](@ref) runs one thread per voxel or per run of voxels, not per ray, so
# its layout means something else: `layout=(R,)` lets every thread take a run of `R` neighboring
# voxels along `x` instead of one; the last run of a row may be shorter, and `layout=()` is one voxel
# per thread. A thread loops over the views and, within each view, over the voxels of its run. For
# [`ConeBeam`](@ref) and [`ParallelBeam`](@ref) geometries the voxels of a run do not each start from
# scratch: where a voxel lands on the detector follows from where its neighbor lands by adding a step
# that is the same for the whole run in that view (see [Voxel-Driven Method](@ref)); for an
# [`ArcConeBeam`](@ref) every voxel of the run is projected on its own. The result is the same up to
# rounding.
#
# Without `launch`, the voxel-driven projector takes runs of 8 voxels on the CPU and runs of 2 on
# GPUs, in workgroups of the size KernelAbstractions.jl chooses (a run is work per thread, not a
# number of threads). The run lengths were chosen on one CPU and on the GPU of our benchmarks (the
# measurements are in `benchmark/README.md` of the repository, made with `benchmark/tune_launch.jl`,
# which also times them on other devices); on other devices they are a starting point.
# Runs of 16 voxels:
#
# ```julia
# launch = LaunchConfig(; layout=(16,))
# op = VoxelDrivenProjector(image, geometry; launch)
# ```
#
# A layout of another length gives an `ArgumentError`, as does a run for a ray-driven projector:
#
# ```julia
# JosephProjector(image, geometry; launch)    # ArgumentError: the layout must be (), (tu, tv) or (tu, tv, tk)
# ```
