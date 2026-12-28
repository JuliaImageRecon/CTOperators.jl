# # How a Projection Runs
#
# The projection method decides the weights of the voxels (see [System Matrix](@ref)). How a projection
# then runs is a separate question: which work a thread takes, in which order, and which copies help it to read
# memory quickly. All ways give the same result up to rounding, but on a GPU one can take several times as long as
# another. This page is an overview of the ways, how a projector chooses, how much memory it needs for them, and how to
# measure what is best. The other pages of this section describe the ways themselves.
#
# ## Ways to project
#
# The methods of Siddon and Joseph are called *ray-driven*, because each data value has the weights of single rays. That
# does not mean that the work always goes ray by ray:
#
# | projector | forward projection | back projection |
# |:----------|:-------------------|:----------------|
# | [`SiddonProjector`](@ref), [`JosephProjector`](@ref) | whole rays, or [by blocks](@ref "Forward Projection by Blocks") | by rays, or [by voxels](@ref "Back Projection by Voxels") |
# | [`DistanceDrivenProjector`](@ref) | whole detector cells, or [by blocks](@ref "Forward Projection by Blocks") | by detector cells |
# | [`VoxelDrivenProjector`](@ref) | by voxels | by voxels |
#
# In addition, the threads can take rays or voxels in different orders and groups, see [Workgroups, Ray Order and Runs of
# Voxels](@ref).
#
# ## What a projector chooses by itself
#
# When it is created, a projector looks at its device, the image and the geometry, and chooses by fixed rules. It measures
# nothing, so the same call always gives the same projector.
#
# - **On the CPU**: whole rays in the order of the data, and the back projection by rays.
# - **On a GPU**: tiles of 64 neighboring rays. Blocks for large images whose rays cross many slices. The back
#   projection by voxels, if the detector columns run along `z` and the image has several slices.
#
# The keyword `launch` of the projectors takes a [`LaunchConfig`](@ref) that sets some of this by hand; what it leaves
# out follows the rules. `op.launch` is what was given.
#
# ## [How much memory it holds](@id launch-buffer)
#
# Blocks need memory for the copy of the block, and the back projection by voxels for the weighted data of some views.
# The two never run at once, so a projector holds one buffer for both. It is allocated once, when the
# projector is created, not again in the iterations of a solver. Projectors that need none, such as
# those on the CPU by default, have none.
#
# By default there is room for 128 layers of the image or 16 views of the data, whichever is larger; for an image of a single
# slice, 64 views. For cone beams in `Float32`:
#
# | image | detector | buffer | decided by |
# |:------|:---------|:-------|:-----------|
# | 128³ (whole rays) | 128² | 1 MB | 16 views |
# | 256³ | 256² | 35 MB | 128 layers |
# | 512³ | 512² | 138 MB | 128 layers |
# | 512³ | 2048² | 268 MB | 16 views |
# | 1024³ | 1024² | 551 MB | 128 layers |
#
# `buffersize` sets another size in bytes. A block then has as many layers, and a batch as many views, as fit into it:
#
# ```julia
# launch = LaunchConfig(; buffersize=64 * 2^20)       # 64 MiB
# op = JosephProjector(image, geometry; storage=CuArray, launch)
# ```
#
# The main reason to set it is to save memory. The number of views hardly changes the time of the back projection. For
# the forward projection there should be room for at least 64 layers, `(64 + 3) * (ny + 3) * nz * sizeof(T)` bytes for
# `nx × ny × nz` voxels of the element type `T`; this took up to 20 % longer than 128 layers. With only a few
# layers, blocks take longer than whole rays.
#
# The projectors of [`subset`](@ref) and [`subset_blocks`](@ref) share the buffer of the projector they come from, so
# many subsets need no more memory than one projector. For the same reason, a projector with a buffer and its subsets must
# not be applied by several tasks at the same time. `adapt` gives a copy with its own buffer.
#
# ## Measuring instead of guessing
#
# The rules cannot fit every device. [`CTOperators.tune`](@ref), or `launch=:tune` in a constructor, times the
# alternatives for one image and geometry on the device and returns the fastest as a `LaunchConfig`:
#
# 1. **Forward projection**: whole rays, then blocks of 64, 128 and 256 layers.
# 2. **Back projection**: by rays and by voxels, if the geometry allows both. By rays it can take many times as long on
#    a GPU, so 16 views are compared first, and all views only if the two are close.
#
# For the voxel-driven projector it compares runs of 1 to 16 voxels. Each alternative runs once to compile, then up to five
# times, and the shortest time counts, since other programs can only make it longer. An alternative with a buffer, or
# with a larger one, has to be at least 5 % faster. This keeps small differences from costing memory, but times
# vary, so if two alternatives are about equally fast the choice can still differ from run to run.
#
# The tiles and workgroups of rays are not measured, their defaults are kept. [Tune a Projector for Your Device](@ref)
# shows how to use it and when it is worth the time.
#
# ## Where the rules come from
#
# The rules were measured on one GPU, an AMD Radeon RX 7900 XT, and one CPU, an AMD Ryzen 9 9900X (see our
# [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md)). Reading memory in
# order should help on every GPU, so for large images blocks are a good start elsewhere, too. The numbers are less certain:
#
# - The size from which blocks are worth it depends on how fast the GPU is compared with the time it takes to
#   start a block.
# - The best number of layers depends on the cache. The GPU of our benchmarks has a large one (80 MB); with a smaller
#   one, fewer layers may be faster.
#
# If you run many projections on another GPU, measure.
