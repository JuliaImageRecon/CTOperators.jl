# # Forward Projection by Blocks
#
# A forward projection adds up, for every ray, the weighted voxels it passes. On GPUs, much of the time
# goes into reading the voxels, and reading is fast if threads that run together read voxels that are next to each
# other in memory. [`SiddonProjector`](@ref), [`JosephProjector`](@ref) and [`DistanceDrivenProjector`](@ref) can
# therefore take a large image in blocks of layers, instead of tracing every ray through the whole image at once. The
# weights are the same, so the result is the same up to rounding.

using CTOperators
include(joinpath(pkgdir(CTOperators), "docs", "utils", "blocks_figures.jl")) #hide
nothing #hide

# ## Which rays read slowly
#
# The image is stored with `x` varying fastest: the voxels of a row along `x` are next to each other in memory,
# and the next row along `y` follows after the whole row. The figure shows one slice, with the rows as stripes, and the
# pixels that four neighboring rays read in the same step.

fig = blocks_figure() #hide
save("blocks.png", fig) #hide
nothing #hide
# ![Four neighboring rays along y and along x, a block of layers, and its copy with x and y swapped](blocks.png)

# On the left, the rays that run mainly along `y` (blue) read four pixels of the same row. The rays that run mainly along
# `x` (orange) read one pixel of each of four rows, so four separate places in memory. In a scan around the object, about
# half of the rays are of this kind. Another memory order of the image would not help, it would only make the other
# half slow.
#
# ## A swapped copy, one block at a time
#
# For the rays along `x`, the projector copies the image with `x` and `y` swapped. In the copy, neighboring rays read
# pixels of the same row again (on the right). To save memory, it does not copy the whole image, but a block of layers at a
# time (the frame in the middle, by default 128 layers):
#
# 1. Copy the next block of layers into the buffer, with `x` and `y` swapped.
# 2. Trace the rays along `x` through this block only, and add what they collect to the data.
# 3. Repeat until the end of the image.
#
# Views without rays along `x` are left out. A block ends between two layers, so no ray is split inside a voxel or
# between two samples: every voxel gets the same weight as with whole rays. This holds for every geometry, also for a
# [`RayList`](@ref).
#
# ## Staying in the cache
#
# The other rays need no copy, but large images are taken in blocks for them as well, along `y` (or `z`). In 512³
# voxels, the rays of many views read much more than fits into the cache of the GPU. Within a block, rays that run
# shortly after each other read the same part of the image, which is then still in the cache.
#
# ## When it is worth it
#
# Every block starts all its rays again, which takes time. So the projectors take blocks only where they were
# faster in our benchmarks (`forwardprojection=:auto` of [`LaunchConfig`](@ref)): on GPUs, for images with at least 256
# voxels along `x` or `y`, and
#
# - if the rays cross at least 24 slices on their way, as in most cone-beam and helical scans;
# - in Joseph's method, also if they stay in few slices, but the slices are large, 512² voxels or more. It reads
#   more voxels per ray than Siddon's method.
#
# The rays of a parallel beam about the `z` axis stay in one slice. A small slice fits into the cache as a whole, and
# blocks would only add work. On the CPU, the projectors always trace whole rays.
#
# `forwardprojection=:rays` and `:blocks` choose one way for every image and device:

image = GridGeometry((32, 32, 32); center=(0, 0, 0))
geometry = circular_cone_beam(; angles=range(0, 2pi, 61)[1:60], dso=64, dsd=128, nu=32, nv=32, du=2, dv=2)
whole = JosephProjector(image, geometry; launch=LaunchConfig(; forwardprojection=:rays))
blocks = JosephProjector(image, geometry; launch=LaunchConfig(; forwardprojection=:blocks))
x = rand(Float32, 32, 32, 32)
y_whole, y_blocks = whole * x, blocks * x
maximum(abs, y_whole - y_blocks) / maximum(y_whole)

# On an AMD Radeon RX 7900 XT, the forward projection of a cone beam through 512³ voxels takes about 40 % of the time
# by blocks with Joseph's method, and about 60 % with Siddon's and the distance-driven method. For 256³ voxels it is 60 %
# with Joseph's method and almost the same time with the others. More measurements are in our
# [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md). How much memory a block
# takes, and how to change it, is described in [How a Projection Runs](@ref).
#
# [RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl) also reads a swapped copy, of the whole image, and follows the
# rays in bands; the ideas are from there, the implementation is our own.
