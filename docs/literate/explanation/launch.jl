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
# For the ray-driven projectors the forward projection gives identical results in every
# configuration. The back projection gives the same results up to rounding, because the additions
# into the image happen in a different order.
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
# by voxels](@ref "Back Projection by Voxels"), which has the options `backprojection` and `viewbatch`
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
